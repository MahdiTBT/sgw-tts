"""
DMA Data Reader module.

Reads and cleans Dynamic Mechanical Analysis (DMA) frequency sweep data
from text files named like T0.txt, T-10.txt, T20.txt, etc.
"""

import re
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Default column layout for DMA instrument output files
DEFAULT_COLUMNS = [
    'Index', 'Ts', 't', 'f', 'F', 'x', 'Phase', 'F0', 'x0',
    'Tr', 'Storage', 'Loss', 'E^*', 'tan_delta', 'D_p', 'D_Dp',
    'D^*', 'Eta_p', 'Eta_Dp', 'Eta^*',
]


class DMADataReader:
    """
    Read and clean DMA frequency sweep data from T*.txt files.

    Each file corresponds to a single temperature and contains frequency-domain
    measurements of Storage modulus (E'), Loss modulus (E''), and other quantities.

    Parameters
    ----------
    columns : list of str or None
        Column names for the input files. If None, uses default 20-column DMA layout.
    skiprows : int
        Number of header rows to skip (default: 2).
    skipfooter : int
        Number of footer rows to skip (default: 1).
    delimiter : str
        Column delimiter regex (default: whitespace).
    engine : str
        Pandas CSV engine (default: 'python' for regex delimiter support).
    encoding : str
        File encoding (default: 'iso-8859-1').
    outlier_detection : bool
        Whether to apply IQR-based outlier removal (default: False).
    outlier_threshold : float
        IQR multiplier for outlier detection (default: 1.5).
    """

    def __init__(
        self,
        columns=None,
        skiprows=2,
        skipfooter=1,
        delimiter=r'\s+',
        engine='python',
        encoding='iso-8859-1',
        outlier_detection=False,
        outlier_threshold=1.5,
    ):
        self.columns = columns or DEFAULT_COLUMNS
        self.skiprows = skiprows
        self.skipfooter = skipfooter
        self.delimiter = delimiter
        self.engine = engine
        self.encoding = encoding
        self.outlier_detection = outlier_detection
        self.outlier_threshold = outlier_threshold

    def read(self, data_dir):
        """
        Read all T*.txt files from a directory.

        Parameters
        ----------
        data_dir : str or Path
            Directory containing DMA data files.

        Returns
        -------
        dict[float, pd.DataFrame]
            Dictionary mapping temperature (Celsius) to DataFrame with
            columns ['f', 'Storage', 'Loss', 'Ts', 'Tr'] in linear scale.
        """
        data_dir = Path(data_dir)
        file_list = sorted(data_dir.glob("T*.txt"))

        if not file_list:
            logger.warning(f"No files matching 'T*.txt' found in {data_dir}")
            return {}

        data = {}
        for file_path in file_list:
            match = re.findall(r"T(-?\d+)", file_path.name)
            if not match:
                logger.warning(f"Cannot parse temperature from: {file_path.name}")
                continue

            temp = float(match[0])

            try:
                df = pd.read_csv(
                    file_path,
                    delimiter=self.delimiter,
                    skiprows=self.skiprows,
                    skipfooter=self.skipfooter,
                    encoding=self.encoding,
                    engine=self.engine,
                    names=self.columns,
                )
            except Exception as e:
                logger.error(f"Error reading {file_path.name}: {e}")
                continue

            # Keep essential columns
            keep_cols = ['f', 'Storage', 'Loss', 'Ts', 'Tr']
            available = [c for c in keep_cols if c in df.columns]
            df = df[available].copy()

            # Clean
            df = self.clean_dataframe(df)

            if len(df) < 3:
                logger.warning(f"Too few data points after cleaning for T={temp}C, skipping.")
                continue

            data[temp] = df
            logger.info(f"Loaded T={temp:>6.0f}C : {len(df)} points, "
                        f"f=[{df['f'].min():.3f}, {df['f'].max():.1f}] Hz")

        logger.info(f"Loaded {len(data)} temperature files from {data_dir}")
        return data

    def clean_dataframe(self, df):
        """
        Clean a single temperature DataFrame.

        Removes rows with non-positive frequency, Storage, or Loss values.
        Optionally applies IQR-based outlier detection.

        Parameters
        ----------
        df : pd.DataFrame
            Raw data with at least columns ['f', 'Storage', 'Loss'].

        Returns
        -------
        pd.DataFrame
            Cleaned data.
        """
        before = len(df)

        df = df[df['f'] > 0].copy()
        df = df[df['Storage'] > 0]
        df = df[df['Loss'] > 0]

        if self.outlier_detection and len(df) > 10:
            df, _ = self.detect_outliers(df, threshold=self.outlier_threshold)

        df = df.sort_values('f').reset_index(drop=True)

        removed = before - len(df)
        if removed > 0:
            logger.debug(f"Removed {removed} rows during cleaning.")

        return df

    def detect_outliers(self, df, threshold=1.5):
        """
        Detect outliers using IQR on residuals from rolling median.

        Operates in log10 space on both Storage and Loss moduli.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain 'Storage' and 'Loss' columns (linear scale, positive).
        threshold : float
            IQR multiplier (default: 1.5).

        Returns
        -------
        df_clean : pd.DataFrame
            Data with outliers removed.
        outlier_mask : pd.Series
            Boolean mask (True = outlier).
        """
        outlier_mask = pd.Series(False, index=df.index)

        for col in ['Storage', 'Loss']:
            if col not in df.columns:
                continue
            log_vals = np.log10(df[col].clip(lower=1e-30))
            window = max(5, len(df) // 10)
            rolling_med = log_vals.rolling(
                window=window, center=True, min_periods=1
            ).median()
            residuals = log_vals - rolling_med

            q1 = residuals.quantile(0.25)
            q3 = residuals.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - threshold * iqr
            upper = q3 + threshold * iqr

            outlier_mask |= (residuals < lower) | (residuals > upper)

        n_outliers = outlier_mask.sum()
        if n_outliers > 0:
            logger.info(f"Detected {n_outliers} outliers via IQR method.")

        return df[~outlier_mask].copy(), outlier_mask

    def read_pyvisco_csv(self, path, group_tolerance=0.5):
        """Read NREL pyvisco's 'freq_user_raw.csv' format.

        The pyvisco CSV has columns:
            f (Hz), E_stor (MPa), E_loss (MPa), T (C), Set
        where row 0 is a unit row and Set (0..N) groups measurements
        taken at the same nominal temperature.

        Parameters
        ----------
        path : str or Path
            Path to freq_user_raw.csv (or similar pyvisco export).
        group_tolerance : float
            Temperatures are grouped by Set index; the reported temperature
            per group is the mean of its members. Set this if your file has
            no Set column and you want to group by |T| differences.

        Returns
        -------
        dict[float, pd.DataFrame]
            Keys = nominal temperature (C, mean within Set).
            Values = DataFrame with columns ['f', 'Storage', 'Loss'].
        """
        path = Path(path)
        # Read, skipping the unit row (index 0)
        raw = pd.read_csv(path, skiprows=[1])  # header row + unit row
        # pandas read: first row is header, we want to skip the unit row
        # Re-read without skipping to check:
        raw = pd.read_csv(path)
        # The unit row will be strings; drop rows where f is non-numeric
        raw = raw[pd.to_numeric(raw['f'], errors='coerce').notnull()].copy()
        raw['f'] = raw['f'].astype(float)
        raw['E_stor'] = raw['E_stor'].astype(float)
        raw['E_loss'] = raw['E_loss'].astype(float)
        raw['T'] = raw['T'].astype(float)
        if 'Set' in raw.columns:
            raw['Set'] = raw['Set'].astype(int)

        data = {}
        if 'Set' in raw.columns:
            groups = raw.groupby('Set')
        else:
            # Fallback: group by rounded T
            raw['_Tround'] = (raw['T'] / group_tolerance).round() * group_tolerance
            groups = raw.groupby('_Tround')

        for key, group in groups:
            # Nominal temperature = mean of members (rounded to nearest integer)
            T_nom = float(np.round(group['T'].mean()))
            df = pd.DataFrame({
                'f': group['f'].values,
                'Storage': group['E_stor'].values,
                'Loss': group['E_loss'].values,
            })
            df = self.clean_dataframe(df)
            if len(df) >= 3:
                # If two sets happen to map to the same rounded T, keep the
                # one with more points
                if T_nom in data and len(data[T_nom]) >= len(df):
                    continue
                data[T_nom] = df

        logger.info(f"Loaded pyvisco CSV '{path.name}': {len(data)} temperatures")
        return data

    def read_plazek_csv(self, path, temperatures=None):
        """Read mastercurves (Lennon/McKinley) Plazek creep compliance CSV.

        The file has a wide format: row 0 is dataset labels, row 1 is 'X,Y'
        pair headers, and subsequent rows are X (time, s) and Y (compliance)
        values. Each dataset corresponds to a single temperature.

        Parameters
        ----------
        path : str or Path
        temperatures : list of float or None
            The temperatures (C) corresponding to the 10 datasets in order.
            If None, defaults to the canonical Plazek PS values:
            [97, 100.6, 101.8, 104.5, 106.7, 109.6, 114.5, 125, 133.8, 144.9]

        Returns
        -------
        dict[float, pd.DataFrame]
            Keys = temperature (C).
            Values = DataFrame with columns ['t', 'J']
            (time in seconds and creep compliance).

        Notes
        -----
        Plazek data is CREEP COMPLIANCE J(t), NOT DMA moduli. This reader
        returns a different structure — downstream code must handle it
        accordingly (no Prony fitting, only shift factor computation).
        """
        if temperatures is None:
            temperatures = [97.0, 100.6, 101.8, 104.5, 106.7,
                             109.6, 114.5, 125.0, 133.8, 144.9]

        # Read with two header rows
        df = pd.read_csv(path, header=[0, 1])
        n_datasets = df.shape[1] // 2
        if n_datasets != len(temperatures):
            logger.warning(
                f"Plazek: {n_datasets} datasets but {len(temperatures)} temperatures given."
            )

        out = {}
        for i, T in enumerate(temperatures[:n_datasets]):
            col_x = df.columns[2 * i]
            col_y = df.columns[2 * i + 1]
            x = pd.to_numeric(df[col_x], errors='coerce').dropna()
            y = pd.to_numeric(df[col_y], errors='coerce').dropna()
            m = min(len(x), len(y))
            x = x.iloc[:m].values
            y = y.iloc[:m].values
            # Keep only positive, finite data
            mask = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
            x = x[mask]
            y = y[mask]
            if len(x) < 3:
                continue
            out[float(T)] = pd.DataFrame({'t': x, 'J': y}).sort_values('t').reset_index(drop=True)

        logger.info(f"Loaded Plazek CSV '{Path(path).name}': {len(out)} temperatures")
        return out

    def score_data_quality(self, data):
        """
        Score the quality of data for each temperature.

        Parameters
        ----------
        data : dict[float, pd.DataFrame]
            Output from read().

        Returns
        -------
        pd.DataFrame
            Quality scores with columns: Temperature, noise_score, coverage_score,
            n_points, overall_score.
        """
        if not data:
            logger.warning("No data provided.")
            return pd.DataFrame()

        records = []
        for temp in sorted(data.keys()):
            df = data[temp]

            if len(df) < 5:
                records.append({
                    'Temperature': temp,
                    'noise_score': np.nan,
                    'coverage_score': 0.0,
                    'n_points': len(df),
                    'overall_score': 0.0,
                })
                continue

            # Noise: std of residuals from rolling median in log space
            log_storage = np.log10(df['Storage'].clip(lower=1e-30))
            window = max(5, len(df) // 10)
            rolling_med = log_storage.rolling(
                window=window, center=True, min_periods=1
            ).median()
            noise = (log_storage - rolling_med).std()

            # Coverage: frequency range in decades
            f_range = np.log10(df['f'].max()) - np.log10(df['f'].clip(lower=1e-30).min())

            records.append({
                'Temperature': temp,
                'noise_score': noise,
                'coverage_score': f_range,
                'n_points': len(df),
            })

        scores = pd.DataFrame(records)

        if len(scores) == 0:
            return scores

        # Normalize to 0-1 for overall score
        noise_vals = scores['noise_score'].dropna()
        coverage_vals = scores['coverage_score'].dropna()

        if len(noise_vals) > 0 and noise_vals.max() > noise_vals.min():
            noise_norm = 1 - (scores['noise_score'] - noise_vals.min()) / (
                noise_vals.max() - noise_vals.min()
            )
        else:
            noise_norm = 1.0

        if len(coverage_vals) > 0 and coverage_vals.max() > coverage_vals.min():
            coverage_norm = (scores['coverage_score'] - coverage_vals.min()) / (
                coverage_vals.max() - coverage_vals.min()
            )
        else:
            coverage_norm = 1.0

        scores['overall_score'] = 0.6 * noise_norm + 0.4 * coverage_norm

        # Warn about low quality
        for _, row in scores[scores['overall_score'] < 0.3].iterrows():
            logger.warning(
                f"Low quality data for T={row['Temperature']:.0f}C: "
                f"score={row['overall_score']:.2f}"
            )

        return scores
