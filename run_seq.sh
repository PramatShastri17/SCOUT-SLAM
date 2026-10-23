#!/bin/bash

set -e

echo "Running downtown4.yaml"
python run.py ./configs/Dynamic/DROIDW/downtown4.yaml  

sleep 2
echo "Running downtown5.yaml"
python run.py ./configs/Dynamic/DROIDW/downtown5.yaml  