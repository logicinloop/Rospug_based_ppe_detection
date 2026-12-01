
import os
import csv
from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict

# --------------------------------------------------
# CONFIGURATION: Update these paths if needed
# --------------------------------------------------
BASE_DIR = Path(r"E:\Sem 7\RP\ROSPug")

PROJECTS = {
    "Drowsiness": BASE_DIR / "drowsiness",
    "Mask_Gloves": BASE_DIR / "mask_and_gloves",
}

OUTPUT_CSV = BASE_DIR / "file_inventory.csv"
OUTPUT_REPORT = BASE_DIR / "file_inventory_report.txt"

# --------------------------------------------------
# INVENTORY
# --------------------------------------------------
all_files = []
errors = []

for project_name, project_path in PROJECTS.items():
    print(f"\nScanning: {project_name}")
    print(f"Path: {project_path}")

    if not project_path.exists():
        errors.append(f"Missing folder: {project_path}")
        print("WARNING: Folder not found. Check the path.")
        continue

    if not project_path.is_dir():
        errors.append(f"Not a directory: {project_path}")
        continue

    for root, dirs, filenames in os.walk(
        project_path, followlinks=False
    ):
        # Record inaccessible directories rather than silently
        # treating a partial scan as complete.
        for dirname in dirs[:]:
            directory = Path(root) / dirname
            if directory.is_symlink():
                dirs.remove(dirname)

        for filename in filenames:
            filepath = Path(root) / filename

            try:
                if filepath.is_symlink():
                    errors.append(f"Skipped symbolic link: {filepath}")
                    continue

                stat = filepath.stat()
                size = stat.st_size
                extension = filepath.suffix.lower() or "[no extension]"

                record = {
                    "project": project_name,
                    "relative_path": str(
                        filepath.relative_to(project_path)
                    ),
                    "full_path": str(filepath.resolve()),
                    "filename": filepath.name,
                    "extension": extension,
                    "size_bytes": size,
                    "size_KB": round(size / 1024, 2),
                    "size_MB": round(size / (1024 ** 2), 3),
                    "modified": datetime.fromtimestamp(
                        stat.st_mtime
                    ).isoformat(timespec="seconds"),
                }

                all_files.append(record)

            except (OSError, PermissionError) as exc:
                errors.append(f"Could not inspect {filepath}: {exc}")

# --------------------------------------------------
# SORT AND SAVE COMPLETE CSV
# --------------------------------------------------
all_files.sort(
    key=lambda item: (item["project"], -item["size_bytes"])
)

columns = [
    "project", "relative_path", "full_path", "filename",
    "extension", "size_bytes", "size_KB", "size_MB", "modified"
]

with OUTPUT_CSV.open(
    "w", newline="", encoding="utf-8-sig"
) as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=columns)
    writer.writeheader()
    writer.writerows(all_files)

# --------------------------------------------------
# CREATE SUMMARY REPORT
# --------------------------------------------------
lines = []
lines.append("PROJECT FILE INVENTORY")
lines.append("=" * 80)
lines.append(f"Generated: {datetime.now().isoformat(timespec='seconds')}")
lines.append(f"Total files scanned: {len(all_files)}")
lines.append("")

for project_name in PROJECTS:
    files = [
        item for item in all_files
        if item["project"] == project_name
    ]

    total_bytes = sum(item["size_bytes"] for item in files)

    lines.append("-" * 80)
    lines.append(f"PROJECT: {project_name}")
    lines.append(f"File count: {len(files)}")
    lines.append(
        f"Total size: {total_bytes / (1024 ** 3):.3f} GiB "
        f"({total_bytes / (1000 ** 3):.3f} GB)"
    )
    lines.append("")

    # Count files and sizes by extension
    extension_counts = Counter(item["extension"] for item in files)
    extension_sizes = defaultdict(int)

    for item in files:
        extension_sizes[item["extension"]] += item["size_bytes"]

    lines.append("FILE TYPES (sorted by total size):")

    for ext, size in sorted(
        extension_sizes.items(),
        key=lambda pair: pair[1],
        reverse=True
    ):
        lines.append(
            f"  {ext:20s} "
            f"files={extension_counts[ext]:5d}  "
            f"size={size / (1024 ** 2):10.2f} MiB"
        )

    lines.append("")
    lines.append("TOP 30 LARGEST FILES:")

    for item in sorted(
        files,
        key=lambda entry: entry["size_bytes"],
        reverse=True
    )[:30]:
        lines.append(
            f"  {item['size_MB']:10.3f} MB | "
            f"{item['relative_path']}"
        )

    lines.append("")

lines.append("-" * 80)
lines.append("SCAN WARNINGS / ERRORS:")

if errors:
    lines.extend(f"  {error}" for error in errors)
else:
    lines.append("  None")

lines.append("")
lines.append(
    "Note: File sizes are based on filesystem metadata. "
    "No model weights or other file contents were loaded."
)

OUTPUT_REPORT.write_text("\n".join(lines), encoding="utf-8")

# --------------------------------------------------
# CONSOLE SUMMARY
# --------------------------------------------------
print("\n" + "=" * 65)
print("INVENTORY COMPLETE")
print("=" * 65)
print(f"Files scanned: {len(all_files)}")
print(f"CSV inventory: {OUTPUT_CSV}")
print(f"Summary report: {OUTPUT_REPORT}")

for project_name in PROJECTS:
    files = [
        item for item in all_files
        if item["project"] == project_name
    ]
    size = sum(item["size_bytes"] for item in files)
    print(
        f"{project_name}: {len(files)} files, "
        f"{size / (1024 ** 3):.3f} GiB"
    )

print(f"Warnings/errors: {len(errors)}")
