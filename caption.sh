export TF_ENABLE_ONEDNN_OPTS=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "caption"
python3 -m src.caption \
    --image-path ./data/raw/public-test-images \
    --weights-path ./data/output/checkpoints/model_best.weights.h5 \
    --caption-save-path ./data/output/caption_images \
    --beam-width 5 \
    --d-model 512 \
    --decoder-layers 4 \
    --num-heads 8 \
    --dff 2048 \
    --max-seq-len 40