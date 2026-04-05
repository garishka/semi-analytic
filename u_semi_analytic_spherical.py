import sys
import re
import logging.config
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, asdict, fields
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from fractions import Fraction

import numpy as np
from scipy.optimize import brentq
from scipy.integrate import tanhsinh

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import ListedColormap
from matplotlib.ticker import FuncFormatter, MultipleLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable

import utilities_gr as ugr


LOG_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "precise": {"format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s"},
        "brief": {"format": "%(levelname)s: %(message)s"},
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "level": "INFO",
            "formatter": "brief",
        },
        "file": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "DEBUG",
            "formatter": "precise",
            "filename": "simulation.log",
            "maxBytes": 5 * 1024 * 1024,
            "backupCount": 2,
        },
    },
    "root": {
        "level": "DEBUG",
        "handlers": ["console", "file"],
    },
}
for annoying in ["matplotlib", "numpy", "scipy", "PIL"]:
        logging.getLogger(annoying).setLevel(logging.WARNING)

def setup_logging():
    is_testing = "doctest" in sys.modules or "--test" in sys.argv
    log_name = "doctest.log" if is_testing else "simulation.log"

    LOG_CONFIG["handlers"]["file"]["filename"] = log_name
    logging.config.dictConfig(LOG_CONFIG)

setup_logging()     # don't move the setup in main(), it does weird shit

def log_and_raise(logger: logging.Logger, msg: str, exception_cls: type = ValueError):
    logger.error(msg)
    raise exception_cls(msg)

BAND_COLORS_DARK = [
    "#cc0000", # k=0: Deep Red
    "#e65c00", # k=1: Burnt Orange
    "#b38f00", # k=2: Dark Goldenrod
    "#86b300", # k=3: Olive Green
    "#4d9900", # k=4: Forest Green
    "#009933", # k=5: Deep Mint
    "#009999", # k=6: Dark Cyan
    "#006699", # k=7: Deep Sky Blue
    "#0033cc", # k=8: Cobalt Blue
    "#4b0082"  # k=9: Indigo
]


def phi_fmt(val, pos=None, den_lim=18, tol=1e-12):
    """Format φ tick values as rational multiples of π when possible."""
    x = val / np.pi

    q = Fraction(x).limit_denominator(den_lim)
    if abs(float(q) - x) < tol:
        p, qd = q.numerator, q.denominator
        if p == 0:
            return r"$0$"
        if qd == 1:
            return rf"${p}\pi$" if p != 1 else r"$\pi$"
        return rf"$\tfrac{{{p}}}{{{qd}}}\pi$"
    else:
        return rf"${x:.2f}\pi$"


# A pair of numpy arrays (alpha, beta) representing the angular coordinates
# of a specific image of the circular orbit on the observer's sky.
GeodesicBranch = Tuple[np.ndarray, np.ndarray] # ≡ (alpha_arr, beta_arr)

# A container for a single k-th order image, categorized into 'tp' (turning point)
# and 'mono' (monotonic/non-turning) trajectories.
KOrderResult = Dict[str, List[GeodesicBranch]] # ≡ {'tp': [(alpha_arr1, beta_arr1), ...], ...}

# The primary data structure for simulation results, mapping each integer
# order 'k' to its corresponding set of trajectories.
ResultsMapping = Dict[int, KOrderResult] # ≡ { 1: {'tp': [(alpha_arr1, beta_arr1), ...], ...}, 2: ... }

# The complete data structure for a single simulation run.
# This is the "schema" for both the save_npz() input and the load_npz() output.
LensArchive = Dict[str, Union[float, ResultsMapping]]

# Example for LensArchive:
#{
#    'metric_param': 1.1,
#    'r_obs': 5000.0,
#    'inclination': 0.785,
#    'b_crit': 5.196,
#    'r_target': 10.0,
#    'results': {0: {'tp': [(alpha_arr0, beta_arr0)],  'mono': []},
#                1: {'tp': [(alpha_arr1, beta_arr1)],  'mono': [(alpha_arr2, beta_arr2)]}
#               }
#}


@dataclass(frozen=True, kw_only=True)
class LensMetadata:
    """ Immutable skeleton for lensing simulation metadata.

        >>> meta = LensMetadata(metric_param=1.1, r_obs=5000.0, inclination=0.78, b_crit=5.19)
        >>> meta.metric_param
        1.1
        >>> data = meta.to_dict()
        >>> data['b_crit']
        5.19
        >>> isinstance(data, dict)
        True
    """
    metric_param: float
    r_obs: float
    inclination: float
    b_crit: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LensDataHandler:
    """
    Handles the encoding and decoding of simulation data for storage.

    >>> # Encoding/decoding algorithms bijection verification:
    >>> params = (2, 'mono', 1, 'beta')
    >>> key = LensDataHandler._encode_key(*params)
    >>> info = LensDataHandler._decode_key(key)
    >>> (info['k'], info['type'], info['branch'], info['coord']) == params
    True
    >>> # save_npz()/load_npz() bijection verification, i.e. load_npz ∘ save_npz (LensArchive) = LensArchive
    >>> from pathlib import Path
    >>> import tempfile
    >>> meta = LensMetadata(metric_param= 1.1, r_obs= 5000.0, inclination=0.4*np.pi, b_crit=4.71)
    >>> r_source = 10.0
    >>> res: ResultsMapping = {1: {'tp': [(np.array([1.0]), np.array([2.0])),
    ...                         (np.array([3.0]), np.array([4.0]))]}}
    >>> with tempfile.TemporaryDirectory() as tmpdir:
    ...     LensDataHandler.set_directory(tmpdir)
    ...     LensDataHandler.save_npz(meta, r_source, res, unique_filename=False)
    ...     saved_files = list(Path(tmpdir).glob("*.npz"))
    ...     len(saved_files) == 1
    ...     loaded = LensDataHandler.load_npz(saved_files[0])
    ...     loaded['r_target'] == r_source
    ...     loaded['metric_param'] == meta.metric_param
    ...     np.array_equal(loaded['results'][1]['tp'][0], res[1]['tp'][0])
    True
    True
    True
    True
    """
    logger = logging.getLogger("DataHandler")

    # Regex pattern to match simulation keys against.
    # Example key: k1_tp_b0_alpha
    KEY_PATTERN = re.compile(r"k(?P<k>\d+)_(?P<type>tp|mono)_b(?P<branch>\d+)_(?P<coord>alpha|beta)")
    _KEY_TEMPLATE = "k{k}_{t}_b{b}_{coord}"

    # Every simulation will dump into the same directory.
    _BASE_DIR: Path = Path("data") / Path("semi_analytic")

    @classmethod
    def set_directory(cls, path: Union[str, Path]):
        """ Sets the global simulation's output directory."""
        cls._BASE_DIR = Path(path)
        cls._BASE_DIR.mkdir(parents=True, exist_ok=True)
        cls.logger.info(f"Setting simulation's directory to {cls._BASE_DIR}.")

    @classmethod
    def get_directory(cls):
        """ Returns the global output directory."""
        return cls._BASE_DIR

    @staticmethod
    def _get_timestamp() -> str:
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    @classmethod
    def _generate_filename(cls, meta: LensMetadata, rt: float, unique: bool = True) -> Path:
        # Constructs a (unique) filename using a 'p' for decimal point symbol.
        # Example unique=True: mp01p10_i0p785_rt10p000_20260402_143021.npz
        fmt_func = lambda val, fmt: f"{val:{fmt}}".replace('.', 'p')

        # mp: metric param, i: inclination, rt: r_target
        mp_str = f"mp{fmt_func(meta.metric_param, '04.2f')}"
        i_str = f"i{fmt_func(meta.inclination, '05.3f')}"
        rt_str = f"rt{fmt_func(rt, '06.3f')}"
        ts = f"_{cls._get_timestamp()}" if unique else ""

        name = f"{mp_str}_{i_str}_{rt_str}{ts}.npz"
        return cls._BASE_DIR / name

    @staticmethod
    def _encode_key(k: int, t: str, b: int, coord: str) -> str:
        """Generates a standardized key string for the NPZ archive.

        >>> LensDataHandler._encode_key(1,'tp',2,'alpha')
        'k1_tp_b2_alpha'

        >>> LensDataHandler._encode_key('1','tp',2,'alpha')
        Traceback (most recent call last):
        ...
        TypeError: k must be int, got str

        >>> LensDataHandler._encode_key(1,'tp',-1,'alpha')
        Traceback (most recent call last):
        ...
        ValueError: branch must be a non-negative integer, got -1
        """
        LDH = LensDataHandler

        type_checks = {
            "k": (k, int),
            "type": (t, str),
            "branch": (b, int),
            "coord": (coord, str)
        }

        for name, (value, expected_type) in type_checks.items():
            if not isinstance(value, expected_type):
                msg = (f"{name} must be {expected_type.__name__}, "
                       f"got {type(value).__name__}")
                log_and_raise(logger=LDH.logger, msg=msg, exception_cls=TypeError)

        value_checks = [
            (k < 0, f"k must be a non-negative integer, got {k}"),
            (b < 0, f"branch must be a non-negative integer, got {b}"),
            (t not in ('tp', 'mono'), f"type must be 'tp' or 'mono', got '{t}'"),
            (coord not in ('alpha', 'beta'), f"coord must be 'alpha' or 'beta', got '{coord}'"),
        ]

        for is_invalid, err_msg in value_checks:
            if is_invalid:
                log_and_raise(LDH.logger, err_msg, ValueError)

        return LDH._KEY_TEMPLATE.format(k=k, t=t, b=b, coord=coord)

    @staticmethod
    def _decode_key(key: str) -> Optional[Dict[str, Any]]:
        """
        Parses a flattened NPZ key back into its physical components.
        Returns a dictionary of values or None if 1) the key is metadata (like 'metric_param')
        or 2) is invalid.

        >>> LensDataHandler._decode_key('k1_tp_b2_alpha')
        {'k': 1, 'type': 'tp', 'branch': 2, 'coord': 'alpha'}
        """
        match = LensDataHandler.KEY_PATTERN.match(key)
        if not match:
            return None

        details = match.groupdict()
        return {
            "k": int(details["k"]),
            "type": details["type"],
            "branch": int(details["branch"]),
            "coord": details["coord"]
        }

    @classmethod
    def save_npz(cls, metadata: LensMetadata, r_target: float,
                 results: ResultsMapping, unique_filename=True):
        """ Archives simulation results for a specific source (radial) position into an NPZ file. """
        full_path = cls._generate_filename(metadata, r_target, unique_filename)

        out: Dict[str, Any] = {**metadata.to_dict(), 'r_target': float(r_target)}

        # flatten data before passing it to numpy for saving
        flattened_data = {
            cls._encode_key(k, t, b_idx, c): (
                branches[b_idx][0] if c == 'alpha' else branches[b_idx][1]
            )
            for k, img_dict in results.items()
                for t, branches in img_dict.items()
                    for b_idx in range(len(branches))
                        for c in ['alpha', 'beta']
        }

        out.update(flattened_data)
        try:
            full_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(full_path, **out)
            cls.logger.info(f"Successfully archived simulation: {full_path.name}")

        except OSError as e:
            msg = f"Disk/IO Failure for {full_path.name}: {str(e)}"
            log_and_raise(cls.logger, msg, OSError)

    @classmethod
    def load_npz(cls, filename: Union[str, Path]) -> LensArchive:
        """ Loads the .npz archive and reconstructs the data into a LensArchive.
            If filename is not an absolute path, it looks in the class base directory.
        """
        path = Path(filename)
        if not path.is_absolute():
            path = cls._BASE_DIR / path

        if not path.exists():
            log_and_raise(cls.logger, f"Archive not found: {path}", FileNotFoundError)

        cls.logger.debug(f"Opening NPZ archive: {path.name}")
        with np.load(path, allow_pickle=True) as data:
            out: LensArchive = {}

            tree = lambda: defaultdict(tree)
            temp_results = defaultdict(tree)

            for key, val in data.items():
                decoded = cls._decode_key(key)

                if decoded is None:    # it's metadata -> convert to scalar
                    out[key] = val.item() if (isinstance(val, np.ndarray) and val.ndim == 0) else val
                else:               # simulation data
                    # k order, type (tp/mono), branch, alpha/beta coord
                    k, t, b, coord = decoded.values()

                    # initialize [alpha, beta] placeholder if first time seeing this branch
                    if not isinstance(temp_results[k][t][b], list):
                        temp_results[k][t][b] = [None, None]

                    idx = 0 if coord == "alpha" else 1
                    temp_results[k][t][b][idx] = val

            # convert temporary tree into strict ResultsMapping
            results: ResultsMapping = {}
            for k, types in temp_results.items():
                results[k] = {'tp': [], 'mono': []}
                for t, branches in types.items():
                    results[k][t] = [
                        (branches[b][0], branches[b][1])
                        for b in sorted(branches.keys())
                    ]

            out['results'] = results
            num_images = len(results)
            cls.logger.info(f"Successfully loaded {path.name} (found {num_images} image orders)")
            return out


class SpacetimeBase(ABC):
    """ Abstract base class for spacetimes expressed in (t, r, θ, φ) coordinates."""
    MASS = 1.0
    HAS_PHOTON_SPHERE = True

    @abstractmethod
    def metric(self, r, theta):
        """ Covariant metric tensor components at (r, θ).

            Parameters
            ----------
            r : float
                Radial coordinate.
            theta : float
                Polar coordinate.

            Returns
            -------
            array-like
                Metric components in a representation defined by the subclass
                (e.g. diagonal components, or full tensor g_{μν}).
        """
        ...

    @abstractmethod
    def photon_sphere(self):
        """ Radius of the unstable circular null geodesic."""
        ...

    @abstractmethod
    def ISCO(self):
        """ Radius of the Innermost Stable Circular Orbit (ISCO) for timelike geodesics."""
        ...


class SphericalLensBase(SpacetimeBase, ABC):
    logger = logging.getLogger("PhysicsEngine")

    def __init__(self, r_obs, inclination):

        self.r_obs = r_obs
        self.i = inclination

        self.eta = np.linspace(0.0, 2.0 * np.pi, 361, endpoint=True)

        expr = np.sin(self.eta) * np.tan(self.i)
        self.rhs = np.arccos(-expr / np.sqrt(expr * expr + 1.0))

        self.sin_eta = np.sin(self.eta)
        self.cos_eta = np.cos(self.eta)

        self.r_target = None
        self.b_max = None

        self.eps = 1e-15

    # ------------------------------------------------------------
    # Config
    # ------------------------------------------------------------

    def set_r_source(self, r):
        """Set source radius and corresponding maximum impact parameter."""
        old_r = getattr(self, "r_target", "None") # just in case I shit my pants

        self.r_target = r
        g = self.metric(r, np.pi / 2)
        self.b_max = np.sqrt(-g[3] / g[0])

        SphericalLensBase.logger.info(
            f"Source Shift: r_target updated {old_r} -> {self.r_target:.4f} | "
            f"Derived b_max: {self.b_max:.4f}"
        )

    # ------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------

    def direct_image(self) -> KOrderResult:
        return {
            "mono": self._compute_image(k=0, turning_point=False),
            "tp": self._compute_image(k=0, turning_point=True),
        }

    def secondary_image(self) -> KOrderResult:
        return {
            "mono": self._compute_image(k=1, turning_point=False),
            "tp": self._compute_image(k=1, turning_point=True),
        }

    def higher_image(self, order) -> KOrderResult:
        return {
            "mono": self._compute_image(k=order, turning_point=False),
            "tp": self._compute_image(k=order, turning_point=True),
        }

    def phi_of_b(self, r_source: float, *, num_pts: int = 500, debug: bool = False):
        """Compute φ(b) curves for diagnostic plots using stable sampling."""
        SLBL = SphericalLensBase.logger

        self.set_r_source(r_source)

        b_arr_mono = np.linspace(self.eps, self.b_max, num_pts)
        phi_arr_mono = np.full(num_pts, np.nan)
        for i, b in enumerate(b_arr_mono):
            intervals = self._phi_integral_segments_mono(b)
            phi_arr_mono[i] = self._phi_total_mono(intervals, b)

        r0_brackets = self._r0_bracket()
        total_pts = len(r0_brackets) * num_pts
        b_arr_tp = np.full(total_pts, np.nan)
        phi_arr_tp = np.full(total_pts, np.nan)

        for b_idx, (r_start, r_end) in enumerate(r0_brackets):
            start_idx = b_idx * num_pts
            end_idx = start_idx + num_pts

            r0_seg = np.linspace(r_start, r_end, num_pts)
            b_seg = self._b_from_r0(r0_seg)
            b_arr_tp[start_idx:end_idx] = b_seg

            for i, r0 in enumerate(r0_seg):
                b_val = b_seg[i]
                intervals = self._phi_integral_segments_tp(b_val, r0)
                phi_val = self._phi_total_tp(intervals, r0)

                if np.isfinite(phi_val):
                    phi_arr_tp[start_idx + i] = phi_val
                elif debug:
                    SLBL.debug(
                        f"Numerical Failure | Bracket {b_idx} | "
                        f"index {i}: r0={r0:.8f} -> phi is {phi_val}"
                    )

            if debug:
                phi_seg = phi_arr_tp[start_idx:end_idx]

                SLBL.debug(
                    f"Diagnostic Plotting | Debugging Bracket {b_idx}: "
                    f"r ∈ [{r_start:.3f}, {r_end:.3f}]."
                )

                br0_diagnostic_curves(b_seg, phi_seg, r0_seg, b_idx)

        return (b_arr_mono, phi_arr_mono), (b_arr_tp, phi_arr_tp)

    # ------------------------------------------------------------
    # Image construction
    # ------------------------------------------------------------
    def _compute_image(self, k: int, turning_point: bool):
        rhs = self.rhs + k * np.pi

        branch_results = {}
        for i, target_angle in enumerate(rhs):
            roots_dict = self._solve_phi(target_angle, turning_point)

            for branch_idx, root_val in roots_dict.items():
                if branch_idx not in branch_results:
                    branch_results[branch_idx] = np.full_like(rhs, np.nan)
                branch_results[branch_idx][i] = root_val

        return [self.project_to_screen(b_array) for b_array in branch_results.values()]

    def _solve_phi(self, target_angle: float, turning_point: bool):
        if turning_point:
            def residual(r0):
                b = self._b_from_r0(r0)
                intervals = self._phi_integral_segments_tp(b, r0)
                # Pass r0 as the primary argument to the TP-specific integral
                return self._phi_total_tp(intervals, r0) - target_angle

            return self._find_roots_generic(residual, self._r0_bracket(), mapping=self._b_from_r0)

        else:
            def residual(b):
                intervals = self._phi_integral_segments_mono(b)
                # Pass b as the primary argument to the monotonic-specific integral
                return self._phi_total_mono(intervals, b) - target_angle

            return self._find_roots_generic(residual, self._b_bracket(), mapping=lambda x: x)

    def _phi_total_tp(self, intervals, r0):
        try:
            return sum(w * self._phi_integral_tp(rs, re, r0) for rs, re, w in intervals)
        except Exception:
            return np.nan

    def _phi_integral_tp(self, r_start, r_end, r0):
        # Integrand is anchored to r0, b is implicit: b^2 = v(r0)
        return tanhsinh(f=self._get_integrand_tp, a=r_start, b=r_end, args=(r0,)).integral

    def _get_integrand_tp(self, r: float, r0: float):
        g_r = self.metric(r, np.pi / 2)
        g_0 = self.metric(r0, np.pi / 2)

        v_r = -g_r[3] / g_r[0]
        v_0 = -g_0[3] / g_0[0]

        rad = (-g_r[3] / g_r[1]) * (1.0 - v_r / v_0)
        return 1.0 / np.sqrt(np.abs(rad))

    def _phi_total_mono(self, intervals, b):
        try:
            return sum(w * self._phi_integral_mono(rs, re, b) for rs, re, w in intervals)
        except Exception:
            return np.nan

    def _phi_integral_mono(self, r_start, r_end, b):
        if b == 0.0: return 0.0
        return tanhsinh(f=self._get_integrand_mono, a=r_start, b=r_end, args=(b,)).integral

    def _get_integrand_mono(self, r, b):
        g_r = self.metric(r, np.pi / 2)
        expr = -g_r[3] / g_r[1] * (1.0 + g_r[3] / (g_r[0] * b ** 2))
        return 1.0 / np.sqrt(np.maximum(expr, 1e-18))

    @staticmethod
    def _find_roots_generic(f, brackets, mapping):
        # Helper to handle the root finding and output mapping.
        SLBL = SphericalLensBase.logger

        found_roots = {}
        for idx, (a, b) in enumerate(brackets):
            try:
                fa, fb = f(a), f(b)
                if not (np.isfinite(fa) or np.isfinite(fb)):
                    SLBL.warning(
                        f"Bracket {idx} [{a:.6f}, {b:.6f}] has "
                        f"non-finite boundaries: f(a)={fa}, f(b)={fb}"
                    )

                if fa * fb <= 0:
                    root = brentq(f, a, b, rtol=1e-10)
                    found_roots[idx] = mapping(root)

            except (ValueError, ZeroDivisionError) as e:
                SLBL.error(f"Root finder failed in bracket {idx}: {e}")
                continue

        return found_roots

    def _find_r0(self, b_target: float):
        if b_target <= 0.0 or b_target > self.b_max:
            return None

        def f(r):
            g = self.metric(r, np.pi / 2)
            return -g[3] / g[0] - b_target ** 2

        trial_intervals = self._tp_bracketing()
        # Iterate through intervals from right to left (outermost to innermost)
        for a, b in reversed(trial_intervals):
            if f(a) * f(b) <= 0:
                return brentq(f, a, b_target, rtol=1e-12)

        return None

    def _b_from_r0(self, r0):
        """Calculate impact parameter b for a given turning point r0."""
        g = self.metric(r0, np.pi / 2)
        return np.sqrt(-g[3] / g[0])

    # ------------------------------------------------------------
    # Screen projection
    # ------------------------------------------------------------

    def project_to_screen(self, b):
        g = self.metric(self.r_obs, np.pi / 2)

        x = b * np.sqrt(-g[0] / g[3])

        alpha = np.full_like(x, np.nan)
        beta = np.full_like(x, np.nan)

        mask = np.abs(x) <= 1.0

        zeta = np.arcsin(x[mask])

        alpha[mask] = zeta * self.sin_eta[mask]
        beta[mask] = zeta * self.cos_eta[mask]
        return alpha, beta

    # ------------------------------------------------------------
    # Template methods for subclasses
    # ------------------------------------------------------------

    @abstractmethod
    def _phi_integral_segments_mono(self, b):
        """ Return (r_start, r_end, weight) triplets for monotonic trajectory
            segments. All singular points of the integrand (singularities, vertical
            asymptotes, etc.) must be used as integration boundaries so that each
            interval is regular for the tanhsinh integrator.
        """
        ...

    @abstractmethod
    def _phi_integral_segments_tp(self, b, r0):
        """ Return (r_start, r_end, weight) triplets describing the monotonic
            segments of a trajectory that contains a radial turning point r0.
            All singular points of the integrand (e.g. poles, vertical asymptotes,
            or other non-analytic points) must appear as interval boundaries so that
            each sub-interval is regular for the tanhsinh integrator.
        """
        ...

    @abstractmethod
    def _tp_bracketing(self):
        """ Return a sorted list (asc ord) of radial coordinates that bracket
            possible turning points.

            The intervals between consecutive radii must define monotonic segments
            of the effective potential so that sign changes (f(a)*f(b) < 0) can
            be reliably detected for root finding.
        """
        ...

    @abstractmethod
    def _b_bracket(self):
        """ Return the bracketing interval (a, b) for solving φ(D) = target_angle.
            The bounds must define an interval in the impact parameter D where the
            residual φ(D) − target_angle changes sign.
        """
        ...

    @abstractmethod
    def _r0_bracket(self):
        """ Return a list of radial intervals [r_start, r_end] used to bracket
            the turning point r0 for the root-finder.
        """
        ...


def br0_diagnostic_curves(b_arr, phi_arr, r0_arr, b_idx):
    """ Internal diagnostic tool for visualizing ghost loops in ϕ(b) plot
        (corresponding to multivalued b-regions).
    """
    mask = np.isfinite(phi_arr)
    if not np.any(mask):
        return  # nothing to plot ;(

    indices = np.arange(len(phi_arr))[mask] # helps us represent direction of change

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Diagnostic Curves (Bracket {b_idx})", fontsize=14)

    # Δϕ(r0)
    ax1.scatter(r0_arr[mask], phi_arr[mask], c=indices, cmap='viridis', s=3)
    ax1.set_yscale('log')
    ax1.set_xlabel(r'$r_0$, [M]')
    ax1.set_ylabel(r'$\Delta\phi$, rad')

    # Δϕ(b)
    sc = ax2.scatter(b_arr[mask], phi_arr[mask], c=indices, cmap='viridis', s=3)
    ax2.set_yscale('log')
    ax2.set_xlabel(r'$b$, [M]')
    ax2.set_ylabel(r'$\Delta\phi$, [rad]')

    divider = make_axes_locatable(ax2)
    cax = divider.append_axes("right", size="5%", pad=0.1)
    fig.colorbar(sc, cax=cax, label=r'sampling sequence (start $\rightarrow$ end)')

    plt.tight_layout()
    plt.show()


def diagnostic_inverse_mapping(lens: SphericalLensBase, r_min, r_max, num_pts=500, rtol=1e-10, invalid_mask=None):
    """ Checks if _find_r0() correctly inverts _b_from_r0()."""

    r0_range = np.linspace(r_min, r_max, num_pts)
    b_forward = np.full_like(r0_range, np.nan)
    r0_recovered = np.full_like(r0_range, np.nan)

    #r_left = model.find_r_crit()
    #r_right = model.photon_sphere()
    #ghost_mask = (r0_range >= r_left) & (r0_range <= r_right)
    if invalid_mask is None:
        physical_mask = np.ones_like(r0_range, dtype=bool)
    else:
        physical_mask = ~np.array(invalid_mask)

    for i, r in enumerate(r0_range):
        # forward mapping (calculating b from r0)
        b_val = lens._b_from_r0(r)
        b_forward[i] = b_val

        # inverse mapping (root finding for r0)
        r_rec = lens._find_r0(b_val)
        r0_recovered[i] = r_rec if r_rec is not None else np.nan

    # relative error: |recovered - original| / original
    # numerical stability? never heard of it
    rel_error = np.abs(r0_recovered - r0_range) / r0_range

    # ♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡ ugly plot ♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡♡
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
    timeline = np.arange(num_pts)

    # methods overlap
    ax1.plot(r0_range, b_forward, color='black', alpha=0.3, lw=4, label=r'$b(r_0)$ direct calculation')
    ax1.scatter(r0_recovered, b_forward, c=timeline, cmap='plasma', s=5,
                label=r'$r_0(b)$ root finding', zorder=3)
    ax1.set_xlabel(r'$r_0$, [M]')
    ax1.set_ylabel(r'$b$, [M]')
    ax1.legend()

    # relative error
    ax2.scatter(r0_range[physical_mask], rel_error[physical_mask], s=5, color='k')
    ax2.set_xlabel(r'$r_0$ [M]')
    ax2.set_yscale('log')
    ax2.yaxis.tick_right()
    ax2.yaxis.set_label_position("right")
    ax2.set_ylabel(r'Relative error, $\frac{|r_0(b) - r_0|}{r_0}$')

    ax2.axhline(rtol, color='red', ls='--', alpha=0.5, label=f'target rtol={rtol:.2E}')
    ax2.legend()

    plt.tight_layout()
    plt.show()


class Schwarzschild(SpacetimeBase):
    """ Schwarzschild black hole."""

    def metric(self, r, theta):
        f = 1.0 - (2.0 * self.MASS / r)
        r2 = r * r
        sin_theta = np.sin(theta)

        g00 = -f
        g11 = 1 / f
        g22 = r2
        g33 = r2 * (sin_theta * sin_theta)
        return np.array([g00, g11, g22, g33])

    def photon_sphere(self):
        return 3.0 * self.MASS

    def ISCO(self):
        return 6.0 * self.MASS


class SchwarzschildLens(Schwarzschild, SphericalLensBase):

    def _b_bracket(self):
        return [(self.eps, self.b_max - self.eps), ]

    def _r0_bracket(self):
        return [(self.photon_sphere() + self.eps, self.r_target), ]

    def _tp_bracketing(self):
        return [(self.photon_sphere() + self.eps, self.r_target - self.eps), ]

    def _phi_integral_segments_tp(self, b, r0):
        return [(r0, self.r_target, 1.0),
                (r0, self.r_obs, 1.0)]

    def _phi_integral_segments_mono(self, b):
        return [(self.r_target, self.r_obs, 1.0)]


class GaussBonnet(SpacetimeBase):
    """ Static spherically symmetric compact objects within 4D
        Gauss-Bonnet (GB) gravity. Only GB BH and GB weakly
        naked singularities are currently implemented.

        Parameters
        ----------
        gamma : float
            Gauss–Bonnet coupling constant.
    """
    MAX_GAMMA = 0.75 * np.sqrt(3)

    def __init__(self, gamma):
        self.GAMMA = gamma
        self.HAS_PHOTON_SPHERE = gamma < self.MAX_GAMMA

        self.eps = 1e-15

    def _f(self, r):
        # Metric function f(r) = - g_tt
        r2 = r * r
        g = self.GAMMA
        m = self.MASS

        if g == 0:
            return 1.0 - 2.0 * m / r

        inner_term = np.sqrt(1.0 + 8.0 * g * m / (r2 * r))
        return 1.0 + (r2 / (2.0 * g)) * (1.0 - inner_term)


    def _dfdr(self, r):
        r2 = r * r
        g = self.GAMMA
        m = self.MASS

        if g == 0:
            return 2.0 * m / r2

        inner_term = np.sqrt(1.0 + 8.0 * g * m / (r2 * r))
        return (r / g) * (1.0 - inner_term) + 6.0 * m / (r2 * inner_term)

    def _d2fdr2(self, r):
        r2 = r * r
        r3 = r2 * r
        g = self.GAMMA
        m = self.MASS

        if g == 0:
            return - 4.0 * m / r3

        inner_term = np.sqrt(1.0 + 8.0 * g * m / r3)
        return (1.0 - inner_term) / g - 72.0 * g * m * m / (r2 * inner_term)**3

    def _timelike_inflection_pt(self, r):
        """ Condition for marginally stable timelike circular orbit (ISCO).
            Equivalent to d(L^2)/dr = 0 or V''_eff = 0.
            Simplified form: f(3f' + r f'') - 2r(f')^2 = 0
        """
        # photon sphere at 2f-r*df/dr=0; not relevant, i.e. denom ≠ 0
        f = self._f(r)
        dfdr = self._dfdr(r)
        d2fdr2 = self._d2fdr2(r)

        return f * (3.0 * dfdr + r * d2fdr2) - 2.0 * r * dfdr * dfdr

    def _null_inflection_pt(self, r):
        # condition for inflection point of the null effective potential
        f = self._f(r)
        dfdr = self._dfdr(r)
        d2fdr2 = self._d2fdr2(r)

        return r * r * d2fdr2 - 4.0 * r * dfdr + 6.0 * f

    def r_cutoff(self):
        """ Finds the radial coordinate of the null inflection point to use as a
            numerical boundary between the singularity-dominated 'cliff' region
            and the exterior 'bowl' region.
        """
        if not self.HAS_PHOTON_SPHERE:
            raise NotImplementedError("Inflection point cutoff exist only in weakly naked singularity regime.")

        e = self.eps
        r_pr = self.photon_ring()
        return brentq(self._null_inflection_pt, e, r_pr-e, rtol=1e-10)

    def _dVdr(self, r):
        return (r * self._dfdr(r) - self._f(r)) / r**3

    def metric(self, r, theta):
        r2 = r * r
        sin_th2 = np.sin(theta)
        sin_th2 *= sin_th2
        f =self._f(r)

        g_tt = -f
        g_rr = 1.0/f
        g_thth = r2
        g_phiphi = g_thth * sin_th2
        return np.array([g_tt, g_rr, g_thth, g_phiphi])

    def photon_sphere(self):
        if not self.HAS_PHOTON_SPHERE:
            raise NotImplementedError

        m = self.MASS
        roots = np.roots([1.0, 0.0, -9.0 * m * m, 8.0 * m * self.GAMMA])
        return np.max(roots[np.isreal(roots) & (roots > 0)].real)

    def photon_ring(self):
        if self.GAMMA <= 1 or self.GAMMA > self.MAX_GAMMA:
            return None

        m = self.MASS
        roots = np.roots([1.0, 0.0, -9.0 * m * m, 8.0 * m * self.GAMMA])
        return np.min(roots[np.isreal(roots) & (roots > 0)].real)   # there are two positive roots

    def inner_disk_existence(self):
        if self.GAMMA <= 1 or self.GAMMA > self.MAX_GAMMA:
            return None

        m = self.MASS
        g = self.GAMMA

        def func(r):
            r3 = r ** 3
            mg = m * g
            return r3 * (1.0 - np.sqrt(1.0 + 8.0 * mg / r3)) + 2.0 * mg

        return brentq(func, self.eps, self.photon_ring(), rtol=1e-10)

    def ISCO(self):
        if not self.HAS_PHOTON_SPHERE:
            raise NotImplementedError

        r_ph = self.photon_sphere()
        return brentq(self._timelike_inflection_pt, r_ph+5e-8, 10*r_ph, rtol=1e-10)

    def horizon(self):
        m = self.MASS
        sqrt = np.sqrt(m * m - self.GAMMA)
        return m - sqrt, m + sqrt


class GaussBonnetLens(GaussBonnet, SphericalLensBase):

    def __init__(self, gamma, r_obs, inclination):
        GaussBonnet.__init__(self, gamma)
        SphericalLensBase.__init__(self, r_obs, inclination)

        self.gamma = gamma
        self._r_ph = self.photon_sphere()
        self._r_pr = self.photon_ring()
        self._r_ip = self.r_cutoff()  if gamma > 1. else None   # inflection point for V_eff

        g_tt, _, _, g_phiphi = self.metric(self._r_ph, np.pi / 2)
        self.b_crit = np.sqrt(-g_phiphi / g_tt)

    def _b_bracket(self):
        return [(self.eps, self.b_max), ]

    def find_r_crit(self):
        """Finds the smaller root r_crit where b(r0) = b_crit (at the photon sphere)."""
        b_crit = self.b_crit

        def target(r):
            return self._b_from_r0(r) - b_crit

        try:
            return brentq(target, self.eps, self._r_pr - self.eps)
        except ValueError:
            return np.inf  # fallback if no crossing exists

    def _r0_bracket(self):
        r_crit = self.find_r_crit()
        r_pr = self._r_pr
        r_ph = self._r_ph
        r_s = self.r_target
        e = self.eps

        if r_s < r_pr:
            return [(e, r_crit), ]

        if r_s > r_ph:
            return [(e, r_crit), (r_ph + e, r_s - 1e2*e)]

    def _tp_bracketing(self):
        r_s = self.r_target
        r_ph = self._r_ph
        e = self.eps

        if r_s <= r_ph:
            return [(e, r_s),]

        return [(e, self._r_pr), (r_ph, r_s)]

    def _phi_integral_segments_tp(self, b, r0):
        r_s = self.r_target
        r_ph = self._r_ph
        r_obs = self.r_obs

        if r_s < r_ph:
            e = self.eps
            return [(r0, r_s, 2.0),
                    (r_s, r_ph - e, 1.0),
                    (r_ph + e, r_obs, 1.0)]
        if r0 < r_ph:
            e = self.eps
            return [(r_ph + e, r_s, 1.0),
                    (r0, r_ph - e, 2.0),
                    (r_ph + e, r_obs, 1.0)]
        return [(r0, r_s, 1.0),
                (r0, r_obs, 1.0)]

    def _phi_integral_segments_mono(self, b):
        r_s = self.r_target
        r_ph = self._r_ph
        r_obs = self.r_obs

        if r_s < r_ph:
            e = self.eps
            return [(r_s, r_ph - e, 1.0),
                    (r_ph + e, r_obs, 1.0)]
        return [(r_s, r_obs, 1.0)]

    def _rb(self):
        r_s = self.r_target

        r_vals = np.linspace(0, r_s, 200)
        b_vals = self._b_from_r0(r_vals)

        return r_vals, b_vals


def plot_impact_param_profile(lens: GaussBonnetLens, filename: Union[str, Path]):
    """ Plots the impact parameter profile b(r0). """
    plt.figure(figsize=(5, 3))
    ax = plt.gca()

    plt.axvline(lens.photon_ring(), color="maroon", linestyle="--",
                label="photon ring", alpha=0.8, lw=0.8)
    plt.axvline(lens.photon_sphere(), color="navy", linestyle="-.",
                label="photon sphere", alpha=0.8, lw=0.8)

    r, b = lens._rb()
    plt.plot(r, b, color="black", linewidth=1)

    plt.xlim(0, np.nanmax(r))
    plt.ylim(0, np.nanmax(b))

    ax.xaxis.set_major_locator(ticker.MultipleLocator(1.0))
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(4))

    ax.tick_params(which='major', length=7, width=1.0)
    ax.tick_params(which='minor', length=4, width=0.7)

    plt.xlabel(r"$r_0$ [$M$]", fontsize=12)
    plt.ylabel(r"$b$ [$M$]", fontsize=12)

    plt.legend(frameon=True, loc="lower right")
    plt.tight_layout()

    plt.savefig(filename, dpi=300)
    plt.show()


def plot_gauss_bonnet_photon_orbits(filename, n_bh=250, n_outer=400, n_inner=600):
    palette = {
        'L_BG': "#EBD3F8", 'L_LITE': "#AD49E1", 'L_MID': "#7A1CAC", 'L_DARK': "#2E073F",
        'R_BG': "#93B1A6", 'R_LITE': "#5C8374", 'R_MID': "#183D3D", 'R_DARK': "#040D12"
    }
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10})

    gamma_c = 0.75 * np.sqrt(3)

    g_bh = np.linspace(0.0, 1.0, n_bh, endpoint=False)
    g_wn = np.concatenate((
        np.linspace(1.0, gamma_c - 0.01, n_outer, endpoint=False),
        gamma_c - np.geomspace(0.01, 1e-6, n_inner)
    ))

    # BH regime
    bh_objs = [GaussBonnet(g) for g in g_bh]
    sqrts = np.sqrt(1 - g_bh ** 2)
    h_in, h_out = 1 - sqrts, 1 + sqrts
    ph_bh = [obj.photon_sphere() for obj in bh_objs]
    isco_bh = [obj.ISCO() for obj in bh_objs]

    # WN regime
    wn_objs = [GaussBonnet(g) for g in g_wn]
    ph_wn = [obj.photon_sphere() for obj in wn_objs]
    pr_wn = [obj.photon_ring() for obj in wn_objs]
    disk_wn = [obj.inner_disk_existence() for obj in wn_objs]
    isco_wn = [obj.ISCO() for obj in wn_objs]

    # actual plotting
    fig, ax = plt.subplots(figsize=(6, 4))

    ax.axvspan(0.0, 1.0, color=palette['L_BG'], alpha=0.3)
    ax.axvspan(1.0, gamma_c, color=palette['R_BG'], alpha=0.3)
    ax.axvline(gamma_c, color=palette['R_BG'], linestyle="--", label=r"$\gamma_c$")

    ax.plot(g_bh, isco_bh, color=palette['L_DARK'], lw=2.5, label="ISCO (BH)")
    ax.plot(g_bh, ph_bh, color=palette['L_MID'], lw=2.0, ls=(0, (5, 1)), label="Photon Sphere (BH)")
    ax.plot(g_bh, h_in, color=palette['L_LITE'], lw=1.5, ls=(0, (3, 1, 1, 1)), label="Horizons")
    ax.plot(g_bh, h_out, color=palette['L_LITE'], lw=1.5, ls=(0, (3, 1, 1, 1, 1, 1)))

    ax.plot(g_wn, disk_wn, color=palette['R_DARK'], lw=1.5, ls=(0, (1, 1)), label="Inner Disk Edge")
    ax.plot(g_wn, isco_wn, color=palette['R_DARK'], lw=2.5, alpha=0.6, label="ISCO (WN)")
    ax.plot(g_wn, ph_wn, color=palette['R_MID'], lw=2.0, ls=(0, (5, 1)), label="Photon Sphere (WN)")
    ax.plot(g_wn, pr_wn, color=palette['R_LITE'], lw=1.5, ls="dashdot", label="Photon Ring (WN)")

    ax.set_xlabel(r"$\hat{\gamma}$", fontsize=12)
    ax.set_ylabel(r"$r$, [M]", fontsize=12)
    ax.set_xlim(0.0, 1.35)
    ax.set_ylim(-0.2, 7.0)

    ax.legend(loc="upper right", bbox_to_anchor=(0.95, 0.74), ncol=2,
              frameon=True, facecolor='white', framealpha=0.8)

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()


# TODO: refactor this shit
def plot_phi_of_b(datasets, phi_min, phi_max, vline=None, *, x_offset=1.0,
                  phi_txt_xpos=0.7, phi_txt_dypos=0.05,
                  k_txt_xpos=1.0, filename='phi_plot.png'):
    """
    datasets: List of tuples:
              ((b_mono, phi_mono), (b_tp, phi_tp))
    phi_min, phi_max: minimal and maximal possible Δϕ for the k=0 band
    """

    # Line styles for multiple datasets
    ls = ['solid', 'dashed', (0, (3, 1, 1, 1, 1, 1)), (0, (1, 1))]
    n = len(ls)

    bands = []
    for k in range(10):
        offset = k * np.pi
        color = BAND_COLORS_DARK[k % len(BAND_COLORS_DARK)]
        bands.append((phi_min + offset, phi_max + offset, color, k))

    fig, ax = plt.subplots(figsize=(3.5, 5), constrained_layout=True)

    # Determine plot limits from all available b-arrays
    all_b_values = []
    for (b_m, _), (b_tp, _) in datasets:
        all_b_values.extend([b_m.max(), b_tp.max()])
    all_b_max = max(all_b_values)

    all_phi_max = bands[-1][1] + (np.pi - phi_max)
    xmin, xmax = 0.0, all_b_max + x_offset

    # Draw k=const regions and text
    for y0, y1, color, k in bands:
        ax.axhspan(y0, y1, facecolor=color, alpha=0.18)
        ax.hlines([y0, y1], xmin=xmin, xmax=xmax,
                  colors=color, linestyles="--", linewidth=0.7)
        ax.text(k_txt_xpos, (k + 0.5) * np.pi, rf"$k={k}$",
                ha="left", va="center", fontsize=11)

    # Photon sphere vertical line
    if vline is not None:
        ax.axvline(vline, color="dimgray", linestyle="-.", lw=0.7)

    for i, ((b_mono, phi_mono), (b_tp, phi_tp)) in enumerate(datasets):
        style = ls[i % n]

        # Plot Monotonic branch (Red)
        ax.plot(b_mono, phi_mono, color="red", lw=1.0, linestyle=style)

        # Plot Turning Point branch (Dark Slategrey)
        ax.plot(b_tp, phi_tp, color="darkslategrey", lw=1.0, linestyle=style)

        # Point P ≡ Connection point where b = b_max
        # Since they are sampled differently, we look for the end of the arrays
        mask_m, mask_tp = np.isfinite(phi_mono), np.isfinite(phi_tp)
        if np.any(mask_m) and np.any(mask_tp):
            # The physical connection point is at the maximum impact parameter
            xP = b_mono[mask_m][-1]
            yP = phi_mono[mask_m][-1]  # phi_mono and phi_tp should meet here

            ax.plot(xP, yP, "ko", markersize=2)
            ax.text(xP + 0.2, yP, rf"$P_{{{i}}}$", ha="left", va="center", fontsize=10)

    # make it pretty
    ax.set_xlabel(r"$b,\;[M]$")
    ax.set_ylabel(r"$\Delta\phi$")

    ax.yaxis.set_major_locator(MultipleLocator(np.pi))
    ax.yaxis.set_minor_locator(MultipleLocator(np.pi / 4))
    ax.yaxis.set_major_formatter(FuncFormatter(phi_fmt))

    ax.xaxis.set_major_locator(MultipleLocator(2.5))
    ax.xaxis.set_minor_locator(MultipleLocator(0.5))

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(0.0, all_phi_max)

    ax.margins(x=0, y=0)

    plt.savefig(filename, dpi=300)
    plt.show()

def plot_orbits(data: LensArchive, b_max, filename):
    r_obs = data["r_obs"]
    b_crit = data["b_crit"]
    results = data["results"]  # Dict[int, KOrderResult]

    fig, ax = plt.subplots(figsize=(5, 5))

    angle_limit = np.arctan2(b_max, r_obs)
    ax.set_xlim(-angle_limit, angle_limit)
    ax.set_ylim(-angle_limit, angle_limit)
    ax.set_aspect('equal', adjustable='box')
    ax.set_facecolor('white')

    ax.set_xlabel(r'$x, \; [M]$', fontsize=12)
    ax.set_ylabel(r'$y, \; [M]$', fontsize=12)

    mpl.rcParams['hatch.linewidth'] = 0.2
    ps_params = dict(
        xy=(0.0, 0.0),
        radius=np.arctan2(b_crit, r_obs),
        facecolor='none',
        edgecolor='#444444',
        hatch='////////',
        linewidth=0.5,
        alpha=0.6
    )

    photon_sphere = plt.Circle(**ps_params)
    ax.add_patch(photon_sphere)

    for k, k_result in results.items():
        color = BAND_COLORS_DARK[k % len(BAND_COLORS_DARK)]

        for alpha, beta in k_result.get("mono", []):
            ax.plot(beta, alpha, color=color, lw=1.0, linestyle='-.', alpha=0.8)

        for alpha, beta in k_result.get("tp", []):
            ax.plot(beta, alpha, color=color, lw=1.0)

    ax.set_xlabel(r'$x, \; [M]$')
    ax.set_ylabel(r'$y, \; [M]$')

    @FuncFormatter
    def major_formatter(x, pos):
        val = x * (b_max / angle_limit)
        return f"{val:.0f}"

    ax.xaxis.set_major_formatter(major_formatter)
    ax.yaxis.set_major_formatter(major_formatter)

    step_m_major = 5.0
    step_m_minor = 1.0

    scale = angle_limit / b_max
    ax.xaxis.set_major_locator(MultipleLocator(step_m_major * scale))
    ax.xaxis.set_minor_locator(MultipleLocator(step_m_minor * scale))
    ax.yaxis.set_major_locator(MultipleLocator(step_m_major * scale))
    ax.yaxis.set_minor_locator(MultipleLocator(step_m_minor * scale))

    ax.set_aspect('equal')
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()


# TODO: fix this shit
def plot_combined_results(mdl, npz_path, orbits=(6+1e-10, 10, 20, 25), filename="comparison.png"):
    data = np.load(npz_path)
    grid_size = int(data["grid_size"][0])
    pairs = ugr.load_arr_pairs(data)

    b_min, b_max = data["beta_range"][0] - np.pi, data["beta_range"][-1] - np.pi
    a_min, a_max = data["alpha_range"][0], data["alpha_range"][-1]

    fig, ax = plt.subplots(figsize=(8, 8))

    plot_configs = [
        ("primary_img", "darkorange", 0.6),  # k=0
        ("secondary_img", "navy", 0.6),  # k=1
        ("higher_img", "gray", 0.4)  # k>=2
    ]

    for key, color, alpha in plot_configs:
        if key in pairs:
            pid, _ = pairs[key]

            mask = np.full((grid_size, grid_size), np.nan)
            x_idx, y_idx = divmod(pid, grid_size)

            mask[y_idx, x_idx] = 1.0

            ax.imshow(mask, extent=(b_min, b_max, a_min, a_max),
                      cmap=ListedColormap([color]), alpha=alpha,
                      origin='upper', aspect='equal', interpolation='none')

    ax.set_aspect('equal', adjustable='box')

    for r_s in orbits:
        mdl.set_r_source(r_s)

        a2, b2 = mdl.higher_image(2)
        ax.plot(b2, a2, color='gray', lw=0.4, zorder=6)

        a1, b1 = mdl.secondary_image()
        ax.plot(b1, a1, color='mediumblue', lw=0.8, zorder=5)

        direct = mdl.direct_image()

        ax.plot(direct["tp"][1], direct["tp"][0], color='darkorange', lw=0.8, zorder=3)
        ax.plot(direct["mono"][1], direct["mono"][0], color='darkorange', lw=0.8, ls='--', zorder=3)

        ax.text(0, np.nanmax(direct["tp"][0]), f"${r_s:.0f}M$",
                fontsize=9, ha='center', va='bottom', backgroundcolor='none')

    ax.set_xlim(b_min, b_max)
    ax.set_ylim(a_min, a_max)
    ax.set_xlabel(r"$-\beta$")
    ax.set_ylabel(r"$\alpha$")

    plt.tight_layout()
    plt.savefig(filename, dpi=300)

if __name__ == "__main__":
    #plot_combined_results(model, "data/kerr0p00_disk_04Feb2026_at23h16m19s.npz")
    #mdl = SchwarzschildLens(r_obs=5000, inclination=(8 / 9) * np.pi / 2)
    #isco = mdl.ISCO()
    #phi_min = mdl.rhs.min()
    #phi_max = mdl.rhs.max()
    #plot_phi_of_D(datasets=(mdl.phi_of_b(r_source=isco),
    #                        mdl.phi_of_b(r_source=10)),
    #              phi_min=phi_min, phi_max=phi_max, vline=np.sqrt(27),
    #              filename='img_formation_diagram_test.png')
    g = 1.1
    ro = 5000
    i = (8 / 9) * np.pi / 2

    model = GaussBonnetLens(gamma=g,
                            r_obs=ro,
                            inclination=i)
    b_crit = model.b_crit
    b_max = model.b_max

    lens_meta = LensMetadata(metric_param=g,
                             r_obs=ro,
                             inclination=i,
                             b_crit=b_crit)

    rt = 10
    model.set_r_source(rt)

    sim_res : ResultsMapping = {}
    for i in range(5):
        sim_res[i] = model.higher_image(i)
