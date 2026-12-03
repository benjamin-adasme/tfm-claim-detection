#!/bin/bash

hf download chenxwh/AVeriTeC \
    --include "data/*" \
    --local-dir ./_tmp_hf

mkdir -p ./data/raw
mv ./_tmp_hf/data/* ./data/raw
rm -rf ./_tmp_hf
