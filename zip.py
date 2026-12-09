from datetime import datetime
from pathlib import Path
import zipfile


MAX_FILE_SIZE_BYTES = 2 * 1024 * 1024


def zip_python_files(root_dir=".", output_zip=None):
    root_path = Path(root_dir).resolve()

    if output_zip is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_zip = root_path / f"python_codes_{timestamp}.zip"
    else:
        output_zip = Path(output_zip).resolve()

    python_files = sorted(
        file_path
        for file_path in root_path.rglob("*.py")
        if file_path.is_file()
        and file_path != output_zip
        and file_path.stat().st_size < MAX_FILE_SIZE_BYTES
    )

    if not python_files:
        print("❌ No Python (.py) files smaller than 2 MB found.")
        return None

    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for file_path in python_files:
            rel_path = file_path.relative_to(root_path)
            zf.write(file_path, arcname=rel_path)
            print(f"📦 Added: {rel_path}")

    size_kb = output_zip.stat().st_size / 1024
    print(f"\n✅ Zipped {len(python_files)} Python file(s) -> {output_zip} ({size_kb:.1f} KB)")
    return output_zip


if __name__ == "__main__":
    zip_python_files()