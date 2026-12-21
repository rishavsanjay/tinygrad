"""Offline photo search on Adreno 830. Run with DEV=QCOM:IR3 IMAGE=1."""
import argparse, importlib.metadata, importlib.util, io, os, subprocess, sys, sysconfig, tempfile, time, urllib.request, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TINYMESA_ANDROID_URL = "https://nightly.link/tinygrad/tinymesa/workflows/compile/main/tinymesa-whl-mesa-26.2.5-android.zip"


def _is_android_termux() -> bool:
  return sys.platform == "android" or "TERMUX_VERSION" in os.environ or "/com.termux/" in sys.prefix


def _so_matches_26_2_5(so: Path) -> bool:
  import ctypes
  try:
    lib = ctypes.CDLL(str(so))
    if not hasattr(lib, "tinymesa_mesa_version"):
      return False
    lib.tinymesa_mesa_version.restype = ctypes.c_char_p
    return lib.tinymesa_mesa_version().decode().startswith("26.2.5")
  except OSError:
    return False


def _install_tinymesa_android() -> None:
  platlib = Path(sysconfig.get_paths()["platlib"])
  print("Installing tinymesa 26.2.5 Android arm64 wheel from tinygrad/tinymesa CI...", flush=True)
  with tempfile.TemporaryDirectory() as tmp:
    archive = Path(tmp) / "tinymesa.zip"
    urllib.request.urlretrieve(TINYMESA_ANDROID_URL, archive)
    with zipfile.ZipFile(archive) as zf:
      whl_name = next((n for n in zf.namelist() if n.endswith(".whl") and "26.2.5" in n), None)
      if whl_name is None:
        raise RuntimeError(f"No tinymesa 26.2.5 wheel found in {TINYMESA_ANDROID_URL}: {zf.namelist()}")
      whl_path = Path(zf.extract(whl_name, tmp))
    cmd = [sys.executable, "-m", "pip", "install", "--no-deps", "--upgrade", "--force-reinstall",
           "--platform", "android_30_arm64_v8a", "--only-binary=:all:", "--target", str(platlib), str(whl_path)]
    if subprocess.run(cmd, check=False).returncode != 0:
      with zipfile.ZipFile(whl_path) as wf:
        for member in wf.namelist():
          if member.startswith("tinymesa/") or ".dist-info/" in member:
            wf.extract(member, platlib)


def _bootstrap_termux() -> None:
  if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
  if os.getenv("SKIP_BOOTSTRAP") == "1" or any(arg in ("-h", "--help") for arg in sys.argv[1:]):
    return
  if not _is_android_termux():
    return
  os.environ.setdefault("DEV", "QCOM:IR3;CPU:CLANG")
  os.environ.setdefault("IMAGE", "1")
  os.environ.setdefault("PARALLEL", "0")
  if Path("/apex/com.android.runtime/lib64/bionic/libc.so").exists():
    os.environ.setdefault("LIBC_PATH", "/apex/com.android.runtime/lib64/bionic/libc.so")

  missing = [pkg for mod, pkg in (("numpy", "numpy"), ("PIL", "pillow"), ("tokenizers", "tokenizers")) if importlib.util.find_spec(mod) is None]
  if missing:
    print(f"Installing missing Python dependencies: {', '.join(missing)}", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--prefer-binary", *missing])

  mesa_env = os.getenv("MESA_PATH")
  if not (mesa_env and Path(mesa_env).is_file()):
    so = Path(sysconfig.get_paths()["platlib"]) / "tinymesa" / "libtinymesa.so"
    try:
      ver = importlib.metadata.version("tinymesa")
    except importlib.metadata.PackageNotFoundError:
      ver = ""
    if not ver.startswith("26.2.5") or not so.is_file() or not _so_matches_26_2_5(so):
      _install_tinymesa_android()

  if os.getenv("SLOP", "1") != "0" and not list((ROOT / "tinygrad/llm/kernels").glob("adreno_int8*.uir")):
    print("Generating static .uir slopkernels...", flush=True)
    subprocess.check_call([sys.executable, "-m", "slopkernels"], cwd=ROOT, env={**os.environ, "DEV": "NULL", "PYTHONPATH": str(ROOT)})


_bootstrap_termux()

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from extra.gemma.model import SearchModel  # noqa: E402


def benchmark(label, fn, runs=10):
  for _ in range(2): fn()
  times = []
  for _ in range(runs):
    start = time.perf_counter()
    fn()
    times.append((time.perf_counter() - start) * 1000)
  print(f'{label} warm median ({runs} runs) {np.median(times):.2f} ms')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('weights', type=Path, help='directory containing emb.litertlm and tokenizer.json')
  parser.add_argument('photos', type=Path, help='directory of JPEG, PNG or WebP images')
  parser.add_argument('query', help='short search phrase')
  parser.add_argument('--interactive', action='store_true', help='keep the model and photo vectors in memory')
  parser.add_argument('--bench', action='store_true', help='measure warm embedding latency on the query and first image')
  args = parser.parse_args()
  paths = sorted(p for p in args.photos.iterdir() if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'})
  if not paths: parser.error('no photos found')
  model = SearchModel(args.weights)
  def embed(path):
    with Image.open(path) as img: return model.image(img)

  print(f'Indexing {len(paths)} photos. First run compiles the model.', flush=True)
  photos = np.stack([embed(p) for p in paths])
  if args.bench:
    jpeg = paths[0].read_bytes()
    benchmark('image', lambda: embed(io.BytesIO(jpeg)))
    benchmark('text', lambda: model.query(args.query))
  query = args.query
  while query:
    start = time.perf_counter()
    scores = photos @ model.query(query)
    best = np.argsort(-scores)[:5]
    print(f'{(time.perf_counter()-start)*1000:.1f} ms')
    for i in best: print(f'{scores[i]:.3f}  {paths[i].name}')
    if not args.interactive: break
    query = input('Search > ').strip()


if __name__ == '__main__': main()
