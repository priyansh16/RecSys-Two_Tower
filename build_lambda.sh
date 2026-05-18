#!/bin/bash
set -e

echo "Building Lambda package..."

# Clean previous build
echo "Cleaning up..."
rm -rf lambda_package lambda_package.zip
mkdir lambda_package

# Install dependencies into the package folder
echo "Installing dependencies..."

pip install \
  torch==2.12.0 \
  faiss-cpu \
  numpy \
  -t lambda_package/

# Copy your source cod
echo "Copying source..."
cp -r src/ lambda_package/
cp src/serving/handler.py lambda_package/

echo "Zipping..."
cd lambda_package
zip -r ../lambda_package.zip . \
  -x "*.pyc" \
  -x "*/__pycache__/*" \
  -x "*/tests/*"
cd ..

echo "Package size:"
du -sh lambda_package.zip