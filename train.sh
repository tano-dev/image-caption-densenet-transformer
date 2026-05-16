echo "Training ..."

python3 -m  src.train \
    --data-dir ./data \
    --save-model-dir ./data/output \
    --batch-size 16 \
    --epochs 20 \
    --lr 1e-4 \
    --d-model 512 \
    --decoder-layers 4 \
    --num-heads 8 \
    --dff 2048 \
    --max-seq-len 40

# Practical Train

# echo "Training ..."

# python3 -m  src.train \
#     --data-dir ./data \
#     --save-model-dir ./data/output \
#     --batch-size 32 \
#     --epochs 20 \
#     --lr 2e-4 \
#     --d-model 512 \
#     --decoder-layers 4 \
#     --num-heads 8 \
#     --dff 2048 \
#     --max-seq-len 40