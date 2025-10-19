import torch
import os
import glob
from PIL import Image
from model import ResNetFeatureExtractor
from tqdm import tqdm
from torchvision import transforms
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
import subprocess

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def extract_features(video_dir, model, device, max_frames=None):
    """Extract features with optional frame sampling"""
    frame_paths = sorted(glob.glob(os.path.join(video_dir, '*.jpg')))
    
    if max_frames and len(frame_paths) > max_frames:
        step = len(frame_paths) // max_frames
        frame_paths = frame_paths[::step][:max_frames]
    
    features = []
    batch_size = 32  

    model.eval()
    with torch.no_grad():
        for i in range(0, len(frame_paths), batch_size):
            batch_paths = frame_paths[i:i+batch_size]
            batch_images = []
            
            for path in batch_paths:
                try:
                    image = Image.open(path).convert('RGB')
                    tensor = transform(image)
                    batch_images.append(tensor)
                except Exception as e:
                    print(f"Error loading {path}: {e}")
                    continue
            
            if batch_images:
                batch_tensor = torch.stack(batch_images).to(device)
                batch_features = model(batch_tensor)
                features.extend(batch_features.cpu())

    if features:
        return torch.stack(features)
    else:
        return torch.zeros((1, 2048))  

def process_video(args):
    """Process a single video - handles .mp4 by extracting frames first"""
    video_path, output_path, label_name, idx, device_id = args
    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    model = ResNetFeatureExtractor().to(device)

    tmp_frame_dir = f"/tmp/frames_{label_name}_{idx}"
    os.makedirs(tmp_frame_dir, exist_ok=True)

    if video_path.endswith('.mp4'):
        cmd = [
            "ffmpeg",
            "-i", video_path,
            "-vf", "fps=5", 
            os.path.join(tmp_frame_dir, "%04d.jpg")
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        frame_dir = tmp_frame_dir
    elif os.path.isdir(video_path):
        frame_dir = video_path
    else:
        return f"Skipped {video_path} - not a video or directory"

    features = extract_features(frame_dir, model, device, max_frames=100)

    save_path = os.path.join(output_path, f"{label_name}_{idx+1}.pt")
    torch.save({
        'features': features,
        'label': 0 if label_name == 'real' else 1,
        'video_name': os.path.basename(video_path),
        'num_frames': features.shape[0]
    }, save_path)

    if os.path.exists(tmp_frame_dir):
        for f in os.listdir(tmp_frame_dir):
            os.remove(os.path.join(tmp_frame_dir, f))
        os.rmdir(tmp_frame_dir)

    return f"Processed {video_path} -> {save_path}"

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    root_dir = "/content/drive/MyDrive/isfcr2/dataset"
    output_dir = "/content/drive/MyDrive/isfcr2/preprocessed_features"
    
    print(f"Input directory: {root_dir}")
    print(f"Output directory: {output_dir}")
    
    if not os.path.exists(root_dir):
        print(f"Input directory not found: {root_dir}")
        print("Please check your dataset path!")
        return
    
    os.makedirs(output_dir, exist_ok=True)

    processed_files = set()
    for label_name in ['real', 'fake']:
        output_path = os.path.join(output_dir, label_name)
        if os.path.exists(output_path):
            processed_files.update(os.listdir(output_path))
    
    print(f"Found {len(processed_files)} already processed files")

    for label_name in ['real', 'fake']:
        input_path = os.path.join(root_dir, label_name)
        output_path = os.path.join(output_dir, label_name)
        os.makedirs(output_path, exist_ok=True)

        if not os.path.exists(input_path):
            print(f"Warning: {input_path} does not exist, skipping...")
            continue

        video_folders = sorted(os.listdir(input_path))
        print(f"Found {len(video_folders)} videos in {label_name} folder")
        
        tasks = []
        for idx, video_name in enumerate(video_folders):
            expected_output = f"{label_name}_{idx+1}.pt"
            if expected_output in processed_files:
                print(f"Skipping {video_name} - already processed")
                continue
                
            video_path = os.path.join(input_path, video_name)
            device_id = 0  
            tasks.append((video_path, output_path, label_name, idx, device_id))

        if not tasks:
            print(f"All {label_name} videos already processed")
            continue

        print(f"Processing {len(tasks)} {label_name} videos...")
        
        for task in tqdm(tasks, desc=f"Processing {label_name}"):
            result = process_video(task)
            if "Error" in result:
                print(result)

        print(f"Completed processing {label_name} videos")

    print(" All preprocessing completed!")
    
    print("\n=== FINAL VERIFICATION ===")
    real_files = len(glob.glob(os.path.join(output_dir, "real", "*.pt")))
    fake_files = len(glob.glob(os.path.join(output_dir, "fake", "*.pt")))
    print(f"Real videos processed: {real_files}")
    print(f"Fake videos processed: {fake_files}")
    print(f"Total videos processed: {real_files + fake_files}")

if __name__ == "__main__":
    main()
