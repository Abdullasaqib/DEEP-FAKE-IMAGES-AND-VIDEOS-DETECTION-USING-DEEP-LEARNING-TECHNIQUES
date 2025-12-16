from transformers import AutoModelForImageClassification, AutoConfig

model_name = "prithivMLmods/deepfake-detector-model-v1"
try:
    config = AutoConfig.from_pretrained(model_name)
    print("ID2LABEL:", config.id2label)
    print("LABEL2ID:", config.label2id)
except Exception as e:
    print(e)
