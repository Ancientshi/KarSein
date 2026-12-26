#!/usr/bin/env bash
set -eu
# MovieLens-1M validation sweep. The two scripts split the L1 grid.
for batch in 512 1024 4096; do
    for bit in '32 32' '64 64' '64 32'; do
        for vec in '4 4' '6 6' '8 8'; do
            for spline in '1 3' '2 5' '3 10'; do
                read -r k grid <<< "$spline"
                for lr in 0.0001 0.001 0.002 0.003; do
                    for entropy in 0.0001 0.00001; do
                        python main.py --dataset ml-1m --epochs 6 --seed 42 \
                            --batch_size "$batch" --bit_width $bit --vec_width $vec \
                            --lr "$lr" --k "$k" --grid "$grid" --emb_dim 16 \
                            --pairwise_multiplication 0 1 --use_bit_wise 1 --use_vec_wise 1 \
                            --reg_l1 0.001 --reg_entropy "$entropy" \
                            --device_index 1 --validation_only
                    done
                done
            done
        done
    done
done
