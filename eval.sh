export TF_ENABLE_ONEDNN_OPTS=0
export TOKENIZERS_PARALLELISM=false

echo "Evaluating model using BLEU score"

python3 -u -m src.eval \
    --data-dir ./data \
    --weights-path ./data/output/checkpoints/model_stage2_best.weights.h5 \
    --beam-width 10 \
    --d-model 512 \
    --decoder-layers 4 \
    --num-heads 8 \
    --dff 2048 \
    --max-seq-len 40