#!/bin/bash
set -e

echo "Installing requirements..."
pip install -r ../requirements.txt

echo "Running torchao patch..."
python patch_torchao.py

echo "Setup completed successfully!"
