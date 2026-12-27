# Verification

From docs/step7s7dc both ../../.venv/bin/python -B results.py | diff -q results.json - and ../../.venv/bin/python -B reconcile.py | diff -q reconcile.txt - matched. git rev-parse HEAD HEAD:app 00d71b4 00d71b4:app confirmed baseline. See ../step7s7dc/VERIFICATION.md for inherited configuration.
