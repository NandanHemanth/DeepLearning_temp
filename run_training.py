#!/usr/bin/env python3
"""
Run training without downloading dataset (dataset already exists)
"""

import sys
from pathlib import Path

# Import everything from project.py except the main function
from project import *

def main():
    """Main training pipeline - skip download"""
    print("="*80)
    print("Medical Image Classification: Lung Disease Detection")
    print("Using PyTorch")
    print("="*80)
    
    # Configuration
    config = Config()
    print(f"\nDevice: {config.DEVICE}")
    print(f"Batch Size: {config.BATCH_SIZE}")
    print(f"Image Size: {config.IMG_SIZE}")
    print(f"Epochs: {config.NUM_EPOCHS}")
    
    # Check if dataset exists
    dataset_dir = config.DATA_DIR / 'COVID-19_Radiography_Dataset'
    organized_dir = config.DATA_DIR / 'organized'
    
    if not dataset_dir.exists():
        print(f"\nError: Dataset not found at {dataset_dir}")
        print("Please download the dataset first.")
        sys.exit(1)
    
    # Organize dataset if not already done
    if not (organized_dir / 'train').exists() or len(list((organized_dir / 'train').glob('*/*.png'))) == 0:
        print("\nOrganizing dataset...")
        dataset_stats = DatasetDownloader.organize_dataset(config.DATA_DIR, organized_dir)
    else:
        print("\nDataset already organized. Counting samples...")
        dataset_stats = {}
        for class_name in config.CLASS_NAMES:
            class_dir_name = class_name.replace(' ', '_')
            train_count = len(list((organized_dir / 'train' / class_dir_name).glob('*.png')))
            val_count = len(list((organized_dir / 'val' / class_dir_name).glob('*.png')))
            test_count = len(list((organized_dir / 'test' / class_dir_name).glob('*.png')))
            dataset_stats[class_name] = {
                'train': train_count,
                'val': val_count,
                'test': test_count,
                'total': train_count + val_count + test_count
            }
            print(f"{class_name}: {train_count} train, {val_count} val, {test_count} test")
    
    # Create data loaders
    print("\nCreating data loaders...")
    train_dataset = ImageFolder(
        organized_dir / 'train',
        transform=get_transforms(config, augment=True)
    )
    val_dataset = ImageFolder(
        organized_dir / 'val',
        transform=get_transforms(config, augment=False)
    )
    test_dataset = ImageFolder(
        organized_dir / 'test',
        transform=get_transforms(config, augment=False)
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE,
        shuffle=True, num_workers=0  # Set to 0 for Windows compatibility
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE,
        shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.BATCH_SIZE,
        shuffle=False, num_workers=0
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Initialize trainer and visualizer
    trainer = ModelTrainer(config)
    visualizer = Visualizer(config)
    report_generator = ReportGenerator(config)
    
    # Track results
    all_histories = {}
    all_results = []
    training_times = {}
    
    # Train models
    print("\n" + "="*80)
    print("MODEL 1: TRADITIONAL CNN")
    print("="*80)
    start_time = time.time()
    cnn_model = TraditionalCNN(num_classes=config.NUM_CLASSES)
    cnn_model, cnn_history = trainer.train_model(
        cnn_model, train_loader, val_loader, 'traditional_cnn'
    )
    cnn_results = trainer.evaluate_model(cnn_model, test_loader, 'Traditional CNN')
    cnn_time = time.time() - start_time
    training_times['Traditional CNN'] = f"{cnn_time/60:.1f} minutes"
    all_histories['Traditional CNN'] = cnn_history
    all_results.append(cnn_results)
    
    # ResNet50
    print("\n" + "="*80)
    print("MODEL 2: RESNET50")
    print("="*80)
    start_time = time.time()
    resnet_model = create_resnet50(num_classes=config.NUM_CLASSES)
    
    # Phase 1: Frozen
    resnet_model, resnet_history_p1 = trainer.train_model(
        resnet_model, train_loader, val_loader, 'resnet50_frozen', num_epochs=10
    )
    
    # Phase 2: Fine-tune
    resnet_model, resnet_history_p2 = trainer.finetune_model(
        resnet_model, train_loader, val_loader, 'resnet50', num_epochs=15
    )
    
    # Combine histories
    resnet_history = {
        'train_loss': resnet_history_p1['train_loss'] + resnet_history_p2['train_loss'],
        'train_acc': resnet_history_p1['train_acc'] + resnet_history_p2['train_acc'],
        'val_loss': resnet_history_p1['val_loss'] + resnet_history_p2['val_loss'],
        'val_acc': resnet_history_p1['val_acc'] + resnet_history_p2['val_acc']
    }
    
    resnet_results = trainer.evaluate_model(resnet_model, test_loader, 'ResNet50')
    resnet_time = time.time() - start_time
    training_times['ResNet50'] = f"{resnet_time/60:.1f} minutes"
    all_histories['ResNet50'] = resnet_history
    all_results.append(resnet_results)
    
    # EfficientNet
    print("\n" + "="*80)
    print("MODEL 3: EFFICIENTNET-B0")
    print("="*80)
    start_time = time.time()
    efficientnet_model = create_efficientnet(num_classes=config.NUM_CLASSES)
    
    # Phase 1: Frozen
    efficientnet_model, eff_history_p1 = trainer.train_model(
        efficientnet_model, train_loader, val_loader, 
        'efficientnet_frozen', num_epochs=10
    )
    
    # Phase 2: Fine-tune
    efficientnet_model, eff_history_p2 = trainer.finetune_model(
        efficientnet_model, train_loader, val_loader, 
        'efficientnet', num_epochs=15
    )
    
    # Combine histories
    eff_history = {
        'train_loss': eff_history_p1['train_loss'] + eff_history_p2['train_loss'],
        'train_acc': eff_history_p1['train_acc'] + eff_history_p2['train_acc'],
        'val_loss': eff_history_p1['val_loss'] + eff_history_p2['val_loss'],
        'val_acc': eff_history_p1['val_acc'] + eff_history_p2['val_acc']
    }
    
    eff_results = trainer.evaluate_model(
        efficientnet_model, test_loader, 'EfficientNetB0'
    )
    eff_time = time.time() - start_time
    training_times['EfficientNetB0'] = f"{eff_time/60:.1f} minutes"
    all_histories['EfficientNetB0'] = eff_history
    all_results.append(eff_results)
    
    # Generate visualizations
    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)
    
    visualizer.plot_training_history(
        all_histories, 
        config.OUTPUT_DIR / 'training_history.png'
    )
    visualizer.plot_confusion_matrices(
        all_results,
        config.OUTPUT_DIR / 'confusion_matrices.png'
    )
    visualizer.plot_roc_curves(
        all_results,
        config.OUTPUT_DIR / 'roc_curves.png'
    )
    visualizer.plot_comparison(
        all_results,
        config.OUTPUT_DIR / 'model_comparison.png'
    )
    
    # Save results summary
    print("\n" + "="*80)
    print("SAVING RESULTS")
    print("="*80)
    
    summary = {
        'models': {},
        'best_model': max(all_results, key=lambda x: x['test_acc'])['model_name']
    }
    
    for results in all_results:
        summary['models'][results['model_name']] = {
            'accuracy': float(results['test_acc']),
            'precision': float(results['precision']),
            'recall': float(results['recall']),
            'f1_score': float(results['f1'])
        }
    
    with open(config.OUTPUT_DIR / 'results_summary.json', 'w') as f:
        json.dump(summary, f, indent=4)
    
    print(f"✓ Results saved to {config.OUTPUT_DIR / 'results_summary.json'}")
    
    # Generate comprehensive report
    report_content = report_generator.generate_report(
        all_results, all_histories, dataset_stats, training_times
    )
    report_generator.save_report(report_content, 'training_report.md')
    
    # Print final summary
    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80)
    print(f"\nBest Model: {summary['best_model']}")
    print("\nModel Performance:")
    for model_name, metrics in summary['models'].items():
        print(f"\n{model_name}:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1_score']:.4f}")
    
    print(f"\n✓ All outputs saved to: {config.OUTPUT_DIR}")
    print("✓ Training report: outputs/training_report.md")
    print("✓ Visualizations: outputs/*.png")
    print("✓ Model weights: outputs/*_best.pth, outputs/*_finetuned.pth")


if __name__ == '__main__':
    main()
