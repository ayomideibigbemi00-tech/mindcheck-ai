# PROJECT PROGRESS TRACKER

project_title = (
    "Detecting Signs of Depression and Anxiety "
    "in Social Media Text Using Transformer Models"
)

completed_tasks = [
    "Python environment setup",
    "Library installation",
    "Computer resource inspection",
    "Dataset inspection",
    "Dataset quality assessment",
    "DistilBERT tokenizer testing",
    "DistilBERT architecture testing",
    "Two-label classification architecture setup"
]

pending_tasks = [
    "Obtain suitable independently labelled dataset",
    "Prepare training and testing data",
    "Fine-tune DistilBERT",
    "Evaluate model performance",
    "Integrate trained model into Streamlit"
]

print("PROJECT:", project_title)

print("\nCOMPLETED TASKS:")
for task in completed_tasks:
    print("[COMPLETED]", task)

print("\nPENDING TASKS:")
for task in pending_tasks:
    print("[PENDING]", task)
