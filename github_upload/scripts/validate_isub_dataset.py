from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import DATA, RESULTS
from isub_generator import components_from_row
from isub_quantification import validate_isub_pattern


def main():
    frame = pd.read_csv(DATA / "episodes.csv", low_memory=False); archive = np.load(DATA / "curves.npz")
    x = archive["x"].astype(float)
    specifications = [
        ("Serum ISUB", "serum_isub" if "serum_isub" in archive.files else "isub", "Serum_ISUB_Performed", "Serum_ISUB_Pattern_Valid"),
        ("Spot Urine ISUB", "urine_isub", "Urine_ISUB_Performed", "Urine_ISUB_Pattern_Valid"),
        ("24-Hour Urine ISUB", "urine_24h_isub", "Urine_24h_ISUB_Performed", "Urine_24h_ISUB_Pattern_Valid"),
    ]
    rows=[]; maximum_percent=0.0
    for test_type,key,performed_column,valid_column in specifications:
        arrays=archive[key]
        for index in np.flatnonzero(frame[performed_column].eq("Y").to_numpy()):
            expected_valid=frame.iloc[index].get(valid_column)=="Y"
            has_array=not np.isnan(arrays[index]).all()
            if expected_valid != has_array:
                raise AssertionError(f"{test_type} validity/array mismatch at {frame.iloc[index].episode_id}")
            if not expected_valid:
                rows.append({"episode_id":frame.iloc[index].episode_id,"test_type":test_type,"valid":False,"classification":"recorded_invalid","issues":frame.iloc[index].get(valid_column.replace("Pattern_Valid","Invalid_Reason"),"")})
                continue
            components=components_from_row(frame.iloc[index],x,arrays[index,0].astype(float))
            morphology=str(frame.iloc[index].get("Biclonal_Morphology","none"))
            validation=validate_isub_pattern(arrays[index].astype(float),x,components,morphology)
            if not validation["valid"]:
                raise AssertionError(f"Stored invalid graph {frame.iloc[index].episode_id}: {validation['issues']}")
            for measurement in validation["measurements"]:
                for result in measurement["channels"].values():
                    if result["evaluable"]:
                        assert result["valid"]
                        assert 0 <= result["percent"] <= 100
                        maximum_percent=max(maximum_percent,float(result["percent"]))
            rows.append({"episode_id":frame.iloc[index].episode_id,"test_type":test_type,"valid":True,"classification":"valid","issues":""})
    results=pd.DataFrame(rows); results.to_csv(RESULTS/"isub_dataset_validation.csv",index=False)
    summary={"evaluated_tests":len(results),"valid_graphs":int(results.valid.sum()),"invalid_patterns_withheld":int((~results.valid).sum()),"maximum_subtraction_percent":maximum_percent,"all_displayed_percentages_in_range":bool(maximum_percent<=100)}
    (RESULTS/"isub_dataset_validation_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(summary)


if __name__=="__main__": main()
