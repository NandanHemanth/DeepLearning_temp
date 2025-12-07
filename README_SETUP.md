# Lung Disease Detection - Setup Guide

## Current Status

✅ Python environment setup
✅ TensorFlow 2.17.0 installed
✅ Keras 3.12.0 installed
✅ All dependencies installed
⚠️ GPU not detected (will use CPU - slower but works)
❌ Dataset not downloaded yet
❌ Kaggle API not configured

## Quick Start

### Option 1: Run with Python Script (Recommended)

1. **Download the dataset manually:**
   - Go to: https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database
   - Download the ZIP file
   - Extract to: `d:\Guild\Project\data\COVID-19_Radiography_Dataset\`

2. **Run the training script:**
   ```bash
   cd d:\Guild\Project
   python lung_disease_train_full.py
   ```

### Option 2: Setup Kaggle API (Automated Download)

1. **Get Kaggle API credentials:**
   - Go to: https://www.kaggle.com/settings/account
   - Scroll to "API" section
   - Click "Create New API Token"
   - Save `kaggle.json` file

2. **Install credentials:**
   - Create folder: `C:\Users\[YourUsername]\.kaggle\`
   - Move `kaggle.json` to that folder

3. **Download dataset:**
   ```bash
   kaggle datasets download -d tawsifurrahman/covid19-radiography-database
   unzip covid19-radiography-database.zip -d ./data/
   ```

4. **Run training:**
   ```bash
   python lung_disease_train_full.py
   ```

## GPU Setup (Optional - For Faster Training)

Your system has:
- NVIDIA RTX 3060 (6GB VRAM)
- CUDA 12.7 installed

To enable GPU:
1. Download CUDA Toolkit 11.8 or 12.x from: https://developer.nvidia.com/cuda-downloads
2. Install it
3. Restart your computer
4. GPU should be automatically detected

**Without GPU:** Training will take ~5-8 hours
**With GPU:** Training will take ~1-2 hours

## Expected Output

The script will:
1. ✓ Check dataset
2. ✓ Create visualizations
3. ✓ Split data (70% train, 15% val, 15% test)
4. ✓ Train Traditional CNN (25 epochs)
5. ✓ Train ResNet50 with transfer learning (10+15 epochs)
6. ✓ Train EfficientNetB0 with transfer learning (10+15 epochs)
7. ✓ Evaluate all models
8. ✓ Generate comparison charts

## Generated Files

- `class_distribution.png` - Dataset distribution chart
- `training_history_comparison.png` - Training metrics over time
- `confusion_matrices.png` - Model prediction accuracy
- `model_comparison.csv` - Performance metrics table
- `traditional_cnn_final.keras` - Trained CNN model
- `resnet50_final.keras` - Trained ResNet50 model
- `efficientnet_final.keras` - Trained EfficientNetB0 model
- Training history JSON files

## Troubleshooting

### "Dataset not found" error
- Make sure dataset is extracted to: `d:\Guild\Project\data\COVID-19_Radiography_Dataset\`
- Check that subdirectories exist: `COVID/images/`, `Normal/images/`, `Viral Pneumonia/images/`

### Memory errors
- Reduce BATCH_SIZE in the script (change from 16 to 8 or 4)
- Close other applications

### Slow training
- This is normal on CPU
- Consider enabling GPU (see GPU Setup section)
- You can reduce EPOCHS from 25 to 10-15 for faster testing

## Next Steps After Training

1. Review the generated visualizations
2. Check model_comparison.csv for performance metrics
3. Use the trained models for predictions on new X-ray images
4. Fine-tune hyperparameters if needed

## Support

If you encounter issues:
1. Check that Python version is 3.9-3.11
2. Ensure all packages are installed: `pip list | grep tensorflow`
3. Verify dataset structure matches expected format
