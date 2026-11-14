# Validation record

Validated locally on 2026-11-09 using the existing project virtual environment.

- Eight automated tests pass: attribution algebra and controls, adapter leakage/missingness, and mocked local-model collection → calibration/audit → matched-cache comparison.
- Real-file adapter checks loaded 1,000 rows from IEEE-CIS, Sparkov train/test, PaySim, BAF Base and all five BAF variants.
- All 13 requested data files passed the presence inventory.
- Streamlit AppTest started the application and selected each of the four dataset families without an exception. Analysis inference was not triggered in this UI check.
- Offline collection and complete replay audits passed for IEEE-CIS (1,000 source rows), Sparkov (1,000), PaySim (100,000), and BAF Base (400,000). Larger PaySim/BAF prefixes provided enough distinct timestamp blocks for chronological partitioning.
- Python compilation, Bash syntax validation, Git whitespace checks, and CSV ignore rules passed.

These checks establish software behavior on the tested inputs. Model HTTP responses in the integration test were mocked. Offline runs emit zero-confidence records. No real LLM benchmark, manuscript table reproduction, multi-backbone measurement, or statistical performance claim is established by this validation record. Windows launcher syntax/execution was not tested on Windows.

Reproduce the portable checks from the repository root:

```bash
python -m unittest discover -s tests -v
python -m compileall -q ecofraud streamlit_app.py LLM_NATIVE_KDD_READY_COMPLETE.py demo_presentation.py
python -m ecofraud.research check-data
```

See the README for collection, replay, and matched-cache comparison commands. Raw datasets and temporary smoke artifacts are excluded from the repository.
