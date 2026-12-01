from datetime import datetime
from pathlib import Path
import zipfile


def zip_all_tickets(root_dir=".", output_zip=None):
    root_path = Path(root_dir).resolve()

    if output_zip is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_zip = root_path / f"all_versions_live_acca_tickets_{timestamp}.zip"
    else:
        output_zip = Path(output_zip).resolve()

    ticket_files = sorted(root_path.glob("**/live_acca_tickets*.json"))

    if not ticket_files:
        print("❌ No live_acca_tickets.json files found.")
        return None

    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for file_path in ticket_files:
            rel_path = file_path.relative_to(root_path)
            zf.write(file_path, arcname=rel_path)
            print(f"📦 Added: {rel_path}")

    size_kb = output_zip.stat().st_size / 1024
    print(f"\n✅ Zipped {len(ticket_files)} file(s) -> {output_zip} ({size_kb:.1f} KB)")
    return output_zip


if __name__ == "__main__":
    zip_all_tickets()