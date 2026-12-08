"""Register the planners for nnU-Net's recursive class discovery."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import nnunetv2


def main():
    root = Path(nnunetv2.__file__).parent
    target = root / "experiment_planning/experiment_planners/coverage_cap_planners.py"
    source = Path(__file__).with_name("planners.py").read_bytes()
    if not target.exists() or target.read_bytes() != source:
        with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temp = Path(stream.name)
            try:
                stream.write(source)
                stream.flush()
                temp.chmod(0o644)
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
    print(target)


if __name__ == "__main__":
    main()
