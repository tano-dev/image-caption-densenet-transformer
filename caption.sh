export TF_ENABLE_ONEDNN_OPTS=0
export TOKENIZERS_PARALLELISM=false

echo "Captioning the test images"

python3 -u -m src.caption \
    --image-path ./data/raw/public-test-images \
    --data-dir ./data \
    --weights-path ./data/output/checkpoints/model_stage2_best.weights.h5 \
    --caption-save-path ./data/output/caption_images \
    --beam-width 10 \
    --d-model 512 \
    --decoder-layers 4 \
    --num-heads 8 \
    --dff 2048 \
    --max-seq-len 40