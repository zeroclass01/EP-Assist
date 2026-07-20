from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json

import pandas as pd
from PIL import Image

from harvard_spep_common import CANONICAL_DIRS, EXT, OUT, RAW, ensure_external_dirs, is_densitogram, patient_id, sample_key


def main() -> None:
    ensure_external_dirs()
    files = sorted(p for p in RAW.rglob("*") if p.is_file())
    rows, by_hash = [], defaultdict(list)
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        by_hash[digest].append(path)
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
            corrupt, error = False, ""
        except Exception as exc:
            width = height = 0
            corrupt, error = True, str(exc)
        rows.append({
            "path": str(path.relative_to(EXT)), "directory": path.parent.name,
            "sample_key": sample_key(path), "patient_id": patient_id(path),
            "image_type": "densitogram" if is_densitogram(path) else "gel",
            "format": path.suffix.lower().lstrip("."), "width": width, "height": height,
            "sha256": digest, "corrupt": corrupt, "error": error,
            "canonical": path.parent.name in CANONICAL_DIRS,
            "mapped_class": CANONICAL_DIRS.get(path.parent.name, "SUPPLEMENTARY_SUBCLASS"),
        })
    inventory = pd.DataFrame(rows)
    inventory["exact_duplicate"] = inventory.sha256.map(inventory.sha256.value_counts()).gt(1)
    inventory.to_csv(OUT / "file_inventory.csv", index=False)

    canonical = inventory[inventory.canonical]
    duplicate_groups = {h: [str(p.relative_to(EXT)) for p in paths] for h, paths in by_hash.items() if len(paths) > 1}
    summary = {
        "all_extracted_files": len(inventory), "canonical_files": len(canonical),
        "canonical_densitograms": int((canonical.image_type == "densitogram").sum()),
        "canonical_gels": int((canonical.image_type == "gel").sum()),
        "canonical_unique_sample_keys": int(canonical.sample_key.nunique()),
        "canonical_unique_patient_ids": int(canonical.patient_id.nunique()),
        "corrupt_images": int(inventory.corrupt.sum()),
        "exact_duplicate_files": int(inventory.exact_duplicate.sum()),
        "exact_duplicate_groups": len(duplicate_groups),
        "class_counts_by_type": canonical.groupby(["mapped_class", "image_type"]).size().unstack(fill_value=0).to_dict("index"),
        "formats": inventory.format.value_counts().to_dict(),
        "supplementary_folders": inventory.loc[~inventory.canonical, "directory"].value_counts().to_dict(),
    }
    (OUT / "data_inventory.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    table = canonical.groupby(["mapped_class", "image_type"]).size().unstack(fill_value=0).reset_index()
    markdown_table = "| " + " | ".join(table.columns) + " |\n| " + " | ".join(["---"] * len(table.columns)) + " |\n"
    markdown_table += "\n".join("| " + " | ".join(map(str, row)) + " |" for row in table.itertuples(index=False, name=None))
    lines = [
        "# Harvard SPEP 공개 데이터 파일 구조 감사", "",
        "- 데이터셋: Lee Nuri, *Dataset of deep learning based protein electrophoresis classification*, Harvard Dataverse V1, DOI 10.7910/DVN/FG9NXZ",
        "- 이용조건: CC0 1.0; Dataverse 메타데이터에 별도 이용조건 없음",
        f"- 압축 해제 파일: {len(inventory):,}개; 6개 주분류 파일: {len(canonical):,}개",
        f"- 주분류 densitogram: {summary['canonical_densitograms']:,}개; gel: {summary['canonical_gels']:,}개",
        f"- 고유 검사 키: {summary['canonical_unique_sample_keys']:,}개; 파일명 기반 환자 ID: {summary['canonical_unique_patient_ids']:,}명",
        f"- 손상 이미지: {summary['corrupt_images']}개; exact duplicate hash 그룹: {summary['exact_duplicate_groups']}개",
        "", "## 주분류별 파일 수", "", markdown_table, "",
        "## 구조상 주의점", "",
        "ZIP에는 논문의 6개 분류 폴더 외에 SPEP_Hypoalb와 SPEP_hypogamma 보조 하위분류가 들어 있다. 이 파일들은 주분류와 중복될 수 있으므로 외부평가 모집단에서 제외했다.",
        "파일명 끝의 `_ca`(대소문자 혼용)는 capillary densitogram이며, 짝을 이루는 기본 PNG는 gel strip이다. 일부 주분류에는 한쪽 짝이 누락되거나 추가된 파일이 있어 XLSX의 1,289쌍과 파일 수가 정확히 일치하지 않는다.",
        "동일 환자 ID가 여러 날짜에 반복되므로 transfer-learning 분할은 반드시 파일명 기반 patient ID로 그룹화한다.",
    ]
    (OUT / "data_inventory.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
