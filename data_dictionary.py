from pathlib import Path
from bs4 import BeautifulSoup
import csv
import re

from liver_study import CYCLE_CONFIG, download_nhanes_file

def parse_nhanes_codebook_htm(htm_path: Path, component: str, cycle: str) -> list[dict]:
    """Extract variable metadata from a cached NHANES .htm codebook file."""
    soup = BeautifulSoup(htm_path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    rows = []

    for section in soup.select("div.pagebreak"):
        dl = section.find("dl")
        if not dl:
            continue

        meta = {}
        for dt, dd in zip(dl.find_all("dt"), dl.find_all("dd")):
            key = re.sub(r"\s+", " ", dt.get_text()).strip().rstrip(":")
            val = re.sub(r"\s+", " ", dd.get_text()).strip()
            meta[key] = val

        var_name = meta.get("Variable Name")
        if not var_name:
            continue

        rows.append({
            "cycle": cycle,
            "component": component,
            "variable_name": var_name,
            "sas_label": meta.get("SAS Label", ""),
            "description": meta.get("English Text", ""),
            "target": meta.get("Target", ""),
            "source_file": htm_path.name,
        })

    return rows


def build_nhanes_data_dictionary(
    cycle: str = "2017-2020",
    components: list[str] | None = None,
    cache_dir: str | Path = "nhanes_cache",
    output_csv: str | Path = "nhanes_data_dictionary.csv",
    force_refresh: bool = False,
) -> Path:
    """Download/cache NHANES .htm codebooks and export a unified CSV data dictionary."""
    if components is None:
        components = ["DEMO", "LUX", "BIOPRO", "CBC", "BMX", "TRIGLY"]

    cfg = CYCLE_CONFIG[cycle]
    cache_path = Path(cache_dir)
    all_rows = []

    for name in components:
        htm_fname = f"{cfg['prefix']}{name}{cfg['suffix']}.htm"
        htm_path = download_nhanes_file(
            filename=htm_fname,
            base_url=cfg["base_url"],
            cache_dir=cache_path,
            force_refresh=force_refresh,
        )
        all_rows.extend(parse_nhanes_codebook_htm(htm_path, name, cycle))

    out_path = Path(output_csv)
    fieldnames = [
        "cycle",
        "component",
        "variable_name",
        "sas_label",
        "description",
        "target",
        "source_file",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"[done] Wrote {len(all_rows)} variable definitions to {out_path}")
    return out_path


# Example usage (call after running load_nhanes_liver_cohort):
if __name__ == "__main__":
    build_nhanes_data_dictionary(
        cycle="2017-2020",
        output_csv="nhanes_2017_2020_dictionary.csv",
    )