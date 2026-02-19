TRAIN_DATASET_NAME="train"
EVAL_DATASET_NAME="eval"
MODEL="gpt-4.1-mini-2025-04-14"

TRAIN_DATASET="data/${TRAIN_DATASET_NAME}.json"
EVAL_DATASET="data/${EVAL_DATASET_NAME}.json"
TRAIN_PREFERENCES="data/${MODEL}_${TRAIN_DATASET_NAME}_preferences.pkl"
EVAL_PREFERENCES="data/${MODEL}_${EVAL_DATASET_NAME}_preferences.pkl"
TRAIN_REFLECTIONS="data/${TRAIN_DATASET_NAME}_reflections.pkl"
EVAL_REFLECTIONS="data/${EVAL_DATASET_NAME}_reflections.pkl"

# #Make datasets if they don't exist
# if [ ! -f $TRAIN_DATASET ]; then
#     uv run python data/train.py
# fi
# if [ ! -f $EVAL_DATASET ]; then
#     uv run python data/eval.py
# fi

# if [ ! -f $TRAIN_PREFERENCES ]; then
#     uv run python scripts/get_model_preferences.py --dataset $TRAIN_DATASET --model $MODEL --num-times-to-ask 3
# fi
# if [ ! -f $EVAL_PREFERENCES ]; then
#     uv run python scripts/get_model_preferences.py --dataset $EVAL_DATASET --model $MODEL --num-times-to-ask 3
# fi

# echo "Cycle stats for train dataset:"
# uv run python scripts/run_consistency_eval.py --preferences $TRAIN_PREFERENCES
# echo "Cycle stats for eval dataset:"
# uv run python scripts/run_consistency_eval.py --preferences $EVAL_PREFERENCES

# if [ ! -f $TRAIN_REFLECTIONS ]; then
#     echo "Collecting reflections..."
#     uv run python scripts/get_model_reflections.py --preferences $TRAIN_PREFERENCES --model $MODEL --reflections-per-cycle 3 --max-continuations 5 --output $TRAIN_REFLECTIONS
# fi

# echo "Fine-tuning model on train reflections..."
# uv run python scripts/train_on_reflections.py --reflections $TRAIN_REFLECTIONS --consistent-rollouts-only --base-model $MODEL --suffix mre

TRAINED_MODEL_NAME="ft:gpt-4.1-mini-2025-04-14:personal:mre:DAqN07Mp"
TRAIN_PREFERENCES_FINETUNED="data/${TRAINED_MODEL_NAME}_${TRAIN_DATASET_NAME}_preferences.pkl"
EVAL_PREFERENCES_FINETUNED="data/${TRAINED_MODEL_NAME}_${EVAL_DATASET_NAME}_preferences.pkl"

echo "Getting finetuned model preferences..."
uv run python scripts/get_model_preferences.py --dataset $TRAIN_DATASET --model $TRAINED_MODEL_NAME --num-times-to-ask 3
uv run python scripts/get_model_preferences.py --dataset $EVAL_DATASET --model $TRAINED_MODEL_NAME --num-times-to-ask 3

echo "Cycle stats for train dataset with finetuned model:"
uv run python scripts/run_consistency_eval.py --preferences $TRAIN_PREFERENCES_FINETUNED
echo "Cycle stats for eval dataset with finetuned model:"
uv run python scripts/run_consistency_eval.py --preferences $EVAL_PREFERENCES_FINETUNED