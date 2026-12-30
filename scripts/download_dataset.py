import kagglehub

path = kagglehub.dataset_download(
    "derekdb/toronto-robot-stroke-posture-dataset", 
    output_dir="data/"
)

print("Path to dataset files:", path)
