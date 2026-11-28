"""Code partagé par les notebooks d'étude (chemins, chargement, filtres, autocorrélation,
résidus Wiener, méthodes d'upsampling, tracés).

Les notebooks de ce dossier font ``from common import ...`` : le noyau Jupyter démarre dans
le dossier du notebook, donc ce fichier est trouvé directement.
"""

import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import convolve, gaussian_filter, maximum_filter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
import filtering_functions as filtering  # noqa: E402, I001
from firefly_detection.config import DATA_DIR, RESULTS_DIR, SYNTHBUSTER_DIR  # noqa: E402

# filtering_functions utilise des API dépréciées (scipy.ndimage.filters, ndarray.shape = ...).
warnings.filterwarnings("ignore", category=DeprecationWarning)

# --------------------------------------------------------------------------------------
# Chemins et paramètres communs
# --------------------------------------------------------------------------------------
FIREFLY_DIR = SYNTHBUSTER_DIR / "firefly"
COCO_DIR = DATA_DIR / "coco" / "test2017"
MEANS_DIR = RESULTS_DIR / "01_mean_autocorr"  # cache des moyennes d'images (notebook 01)
RESIDUALS_DIR = RESULTS_DIR / "02_wiener_residuals"  # cache des moyennes de résidus (notebook 02)

SEED = 0  # graine du tirage de l'ordre des images (mêmes échantillons dans tous les notebooks)
SAMPLE_SIZES = [10, 20, 50, 100]  # N croissants ; le groupe complet est toujours ajouté en dernier
REF_SIZE = (2048, 2048)  # taille Firefly utilisée comme référence dans les comparaisons
LAG = 32  # décalage maximal affiché dans les autocorrélations
lags = np.arange(-LAG, LAG + 1)
N_THREADS = 6  # extraction des résidus Wiener en parallèle


# --------------------------------------------------------------------------------------
# Chargement des images
# --------------------------------------------------------------------------------------
LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114])


def load_luminance(path):
    """Luminance d'une image en float64 (valeurs dans [0, 255])."""
    with Image.open(path) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.float64)
    return rgb @ LUMA_WEIGHTS


def load_rgb(path):
    """Image RGB en uint8, format attendu par filtering_functions."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


def group_by_size(paths):
    """{(largeur, hauteur): [chemins]}, plus grand groupe en premier. Lit seulement les en-têtes."""
    groups = {}
    for p in paths:
        with Image.open(p) as img:
            groups.setdefault(img.size, []).append(p)
    return dict(sorted(groups.items(), key=lambda kv: -len(kv[1])))


def firefly_paths():
    paths = sorted(FIREFLY_DIR.glob("*.png"))
    if not paths:
        msg = f"Aucune image dans {FIREFLY_DIR} : lancer d'abord 00_donnees.ipynb."
        raise FileNotFoundError(msg)
    return paths


def firefly_groups(max_images=None):
    """Images Firefly groupées par taille, dans un ordre aléatoire fixé par SEED.

    Les N premières images d'un groupe forment un échantillon aléatoire, et chaque
    échantillon est inclus dans les suivants. Le tirage est le même que dans
    notebook_1 / notebook_2_wiener, donc les caches de results/ restent valides.
    """
    rng = np.random.default_rng(SEED)
    groups = group_by_size(firefly_paths())
    groups = {size: [g[i] for i in rng.permutation(len(g))] for size, g in groups.items()}
    return {size: g[:max_images] for size, g in groups.items()}


def sample_sizes(n_total):
    """Les N de SAMPLE_SIZES plus petits que n_total, plus n_total."""
    return sorted({n for n in SAMPLE_SIZES if n < n_total} | {n_total})


def coco_paths():
    """Images COCO de la taille la plus fréquente (téléchargées par 00_donnees.ipynb)."""
    files = sorted(COCO_DIR.glob("*.jpg"))
    if not files:
        raise FileNotFoundError(f"Aucune image dans {COCO_DIR} : lancer d'abord 00_donnees.ipynb.")
    size, paths = next(iter(group_by_size(files).items()))
    return size, paths


# --------------------------------------------------------------------------------------
# Outils d'analyse
# --------------------------------------------------------------------------------------
def crop_center(x, half):
    """Carré central de côté 2 * half + 1."""
    cy, cx = x.shape[0] // 2, x.shape[1] // 2
    return x[cy - half : cy + half + 1, cx - half : cx + half + 1]


def autocorrelation(x):
    """Autocorrélation normalisée (R(0, 0) = 1), centrée, calculée par Wiener-Khinchin."""
    x = x - x.mean()
    r = np.fft.ifft2(np.abs(np.fft.fft2(x)) ** 2).real
    return np.fft.fftshift(r / r.flat[0])


def acf_crop(x, lag=LAG):
    """Autocorrélation restreinte aux décalages ±lag."""
    return crop_center(autocorrelation(x), lag)


def axis_profile(x, lag=LAG):
    """R(Δ) pour Δ = 0..lag, moyenne des deux axes."""
    r = acf_crop(x, lag)
    return (r[lag, lag:] + r[lag:, lag]) / 2


def peaks(r, k=8, exclude=2):
    """Les k plus hauts maxima locaux positifs d'une carte d'autocorrélation centrée.

    On ignore les décalages à moins de ``exclude`` px de l'origine et on ne garde qu'un pic
    par paire symétrique (±Δ). Renvoie [(dy, dx, R), ...].
    """
    c = r.shape[0] // 2
    ys, xs = np.nonzero((r == maximum_filter(r, size=3, mode="wrap")) & (r > 0))
    out = [(y - c, x - c, r[y, x]) for y, x in zip(ys, xs, strict=True)
           if max(abs(y - c), abs(x - c)) > exclude and (y - c, x - c) > (0, 0)]
    return sorted(out, key=lambda p: -p[2])[:k]


# --------------------------------------------------------------------------------------
# Filtres passe-haut appliqués à la moyenne des images (notebook 01)
# --------------------------------------------------------------------------------------
GAUSSIAN_SIGMA = 1
K_LAPLACE = np.array([[0, -0.5, 0],
                      [-0.5, 2, -0.5],
                      [0, -0.5, 0]])


def gaussian_residual(x, sigma=GAUSSIAN_SIGMA):
    return x - gaussian_filter(x, sigma, mode="wrap", radius=3)


def laplace_residual(x):
    return convolve(x, K_LAPLACE, mode="wrap")


FILTERS = {"none": lambda x: x, "gaussian": gaussian_residual, "laplace": laplace_residual}


def running_means(paths, checkpoints, load=load_luminance):
    """{n: moyenne des n premières images} pour chaque n de checkpoints, en une seule passe."""
    checkpoints = sorted(set(checkpoints))
    means, acc = {}, None
    for k, path in enumerate(paths[: checkpoints[-1]], 1):
        img = load(path)
        acc = img if acc is None else acc + img
        if k in checkpoints:
            means[k] = acc / k
    return means


def mean_file(size, n):
    return MEANS_DIR / f"mean_{size[0]}x{size[1]}_n{n}.npy"


def cached_means(size, paths, ns):
    """Comme running_means, avec cache dans results/01_mean_autocorr/."""
    files = {n: mean_file(size, n) for n in ns}
    if all(f.exists() for f in files.values()):
        return {n: np.load(f) for n, f in files.items()}
    MEANS_DIR.mkdir(parents=True, exist_ok=True)
    means = running_means(paths, ns)
    for n, m in means.items():
        np.save(files[n], m)
    return means


# --------------------------------------------------------------------------------------
# Résidus Wiener, appliqués à chaque image (notebook 02)
# --------------------------------------------------------------------------------------
LEVELS, WIENER_SIGMA = 4, 5  # niveaux d'ondelettes, écart-type supposé du bruit
VARIANTS = ["noise_extract", "extract_single"]


def residuals(y):
    """Les deux résidus r = y - D(y) d'une image, avant et après wiener_dft (luminance, float32)."""
    r = filtering.rgb2gray(filtering.noise_extract(y, LEVELS, WIENER_SIGMA))
    return {"noise_extract": r, "extract_single": filtering.wiener_dft(r, r.std(ddof=1))}


def running_residual_means(paths, checkpoints, n_threads=N_THREADS):
    """{(variante, n): moyenne des résidus des n premières images}, en une seule passe."""
    checkpoints = sorted(set(checkpoints))
    todo = paths[: checkpoints[-1]]
    chunk = 4 * n_threads
    acc = dict.fromkeys(VARIANTS)
    means, k = {}, 0
    with ThreadPoolExecutor(n_threads) as pool:
        for start in range(0, len(todo), chunk):
            for res in pool.map(lambda p: residuals(load_rgb(p)), todo[start : start + chunk]):
                k += 1
                for v in VARIANTS:
                    acc[v] = res[v].astype(np.float64) if acc[v] is None else acc[v] + res[v]
                if k in checkpoints:
                    for v in VARIANTS:
                        means[v, k] = (acc[v] / k).astype(np.float32)
    return means


def residual_file(variant, size, n):
    return RESIDUALS_DIR / f"{variant}_{size[0]}x{size[1]}_n{n}.npy"


def cached_residual_means(size, paths, ns):
    """Comme running_residual_means, avec cache dans results/02_wiener_residuals/."""
    files = {(v, n): residual_file(v, size, n) for v in VARIANTS for n in ns}
    if all(f.exists() for f in files.values()):
        return {key: np.load(f) for key, f in files.items()}
    RESIDUALS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    means = running_residual_means(paths, ns)
    for key, m in means.items():
        np.save(files[key], m)
    print(f"  {size[0]}x{size[1]} : {max(ns)} images en {time.time() - t0:.0f} s")
    return means


# --------------------------------------------------------------------------------------
# Méthodes d'upsampling x2 (notebook 03)
# --------------------------------------------------------------------------------------
INTERPOLATIONS = {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR,
                  "bicubic": Image.BICUBIC, "lanczos": Image.LANCZOS}


def interpolate(x, method):
    """Upsampling x2 par interpolation PIL (nearest, bilinear, bicubic, lanczos)."""
    img = Image.fromarray(x.astype(np.float32))
    return np.asarray(img.resize((2 * x.shape[1], 2 * x.shape[0]), INTERPOLATIONS[method]),
                      dtype=np.float64)


def transposed_conv(x, kernel):
    """Upsampling x2 par convolution transposée : insertion de zéros puis convolution."""
    u = np.zeros((2 * x.shape[0], 2 * x.shape[1]))
    u[::2, ::2] = x
    return convolve(u, kernel, mode="wrap")


_h = np.array([1, 3, 3, 1]) / 4
_k_random = np.random.default_rng(42).normal(1, 0.5, (3, 3))
TCONV_KERNELS = {"bilinear 4x4": np.outer(_h, _h),
                 "box 3x3": np.ones((3, 3)) * 4 / 9,
                 "random 3x3": _k_random * 4 / _k_random.sum()}


def polyphase_sums(kernel, stride=2):
    """Somme des coefficients du noyau vus par chaque phase (p, q) de la sortie."""
    return np.array([[kernel[p::stride, q::stride].sum() for q in range(stride)]
                     for p in range(stride)])


def upsample_cascade(z, stage, factor):
    """log2(factor) étages x2 successifs, avec le même étage à chaque fois."""
    for _ in range(int(np.log2(factor))):
        z = stage(z)
    return z


# --------------------------------------------------------------------------------------
# Tracés
# --------------------------------------------------------------------------------------
def zoom_ylim(ax, curves, exclude=1):
    """Échelle verticale réglée sur les décalages non nuls (le pic en 0 vaut 1)."""
    m = max(np.abs(c[np.abs(lags) > exclude]).max() for c in curves)
    ax.set_ylim(-1.2 * m, 1.2 * m)


def plot_axis_cuts(row, curves, title, ref=None, zoom=True):
    """Coupes R(0, Δx) (row[0]) et R(Δy, 0) (row[1]) de cartes d'autocorrélation 2D.

    curves : {légende: acf 2D (2 LAG + 1)²} ; ref : (légende, acf 2D) tracée en noir.
    """
    all_curves = dict(curves)
    for name, r in curves.items():
        row[0].plot(lags, r[LAG, :], lw=1.2, label=name)
        row[1].plot(lags, r[:, LAG], lw=1.2, label=name)
    if ref is not None:
        label, r = ref
        all_curves[label] = r
        row[0].plot(lags, r[LAG, :], lw=2, color="black", label=label)
        row[1].plot(lags, r[:, LAG], lw=2, color="black", label=label)
    row[0].set(title=f"{title} : R(0, Δx)", xlabel="Δx (px)")
    row[1].set(title=f"{title} : R(Δy, 0)", xlabel="Δy (px)")
    for ax, cut in zip(row, (lambda r: r[LAG, :], lambda r: r[:, LAG]), strict=True):
        if zoom:
            zoom_ylim(ax, [cut(r) for r in all_curves.values()])
        ax.set_xticks(np.arange(-LAG, LAG + 1, 4))
        ax.grid(alpha=0.3)
    row[0].legend(fontsize=8)


def plot_profiles(curves, title, ref=None, zoom=True):
    """Une figure de deux coupes (voir plot_axis_cuts)."""
    fig, row = plt.subplots(1, 2, figsize=(13, 3.5))
    plot_axis_cuts(row, curves, title, ref, zoom)
    fig.tight_layout()
    plt.show()


def show_residual(ax, x, title, half=64):
    """Carré central d'un résidu, échelle symétrique bleu / rouge."""
    c = crop_center(x, half)
    lim = np.percentile(np.abs(c), 99.5)
    im = ax.imshow(c, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set(title=title, xticks=[], yticks=[])
    return im
