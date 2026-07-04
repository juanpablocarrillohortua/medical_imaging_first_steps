import matplotlib.pyplot as plt
def graficar_historial(history):
    """
    Plots the training and validation history.
    Receives the 'history' dictionary generated in the training loop.
    """
    epochs = range(1, len(history['train_loss']) + 1)

    # Dark background aesthetic configuration
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # --- Loss chart ---
    ax1.plot(epochs, history['train_loss'], label='Training', color='#00FFFF', linewidth=2)
    ax1.plot(epochs, history['val_loss'], label='Validation', color='#FF4500', linestyle='--', linewidth=2)
    ax1.set_title('Model Loss', fontsize=14, pad=15)
    ax1.set_xlabel('Epochs', fontsize=12)
    ax1.set_ylabel('Cross Entropy Loss', fontsize=12)
    ax1.legend(facecolor='#222222', edgecolor='none')
    ax1.grid(True, linestyle=':', alpha=0.3)

    # --- Accuracy chart ---
    ax2.plot(epochs, history['train_acc'], label='Training', color='#00FFFF', linewidth=2)
    ax2.plot(epochs, history['val_acc'], label='Validation', color='#FF4500', linestyle='--', linewidth=2)
    ax2.set_title('Model Accuracy', fontsize=14, pad=15)
    ax2.set_xlabel('Epochs', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.legend(facecolor='#222222', edgecolor='none')
    ax2.grid(True, linestyle=':', alpha=0.3)

    plt.tight_layout()
    plt.show()


def graficar_historial_advanced(history):
    epocas = range(1, len(history['train_loss']) + 1)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Model Evaluation", fontsize=16, fontweight='bold')

    # ── Loss ──────────────────────────────────────────────
    axes[0, 0].plot(epocas, history['train_loss'], 'c-',  label='Training')
    axes[0, 0].plot(epocas, history['val_loss'],   'r--', label='Validation')
    axes[0, 0].set_title('Loss')
    axes[0, 0].set_xlabel('Epochs')
    axes[0, 0].set_ylabel('Cross Entropy Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, linestyle='--', alpha=0.5)

    # ── Accuracy ───────────────────────────────────────────
    axes[0, 1].plot(epocas, history['train_acc'], 'c-',  label='Training')
    axes[0, 1].plot(epocas, history['val_acc'],   'r--', label='Validation')
    axes[0, 1].set_title('Accuracy')
    axes[0, 1].set_xlabel('Epochs')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, linestyle='--', alpha=0.5)

    # ── F1 ────────────────────────────────────────────────
    axes[0, 2].plot(epocas, history['val_f1'], 'g-', label='Validation')
    axes[0, 2].set_title('F1 Score')
    axes[0, 2].set_xlabel('Epochs')
    axes[0, 2].set_ylabel('F1')
    axes[0, 2].set_ylim(0, 1)
    axes[0, 2].legend()
    axes[0, 2].grid(True, linestyle='--', alpha=0.5)

    # ── Precision ─────────────────────────────────────────
    axes[1, 0].plot(epocas, history['val_precision'], 'm-', label='Validation')
    axes[1, 0].set_title('Precision')
    axes[1, 0].set_xlabel('Epochs')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].legend()
    axes[1, 0].grid(True, linestyle='--', alpha=0.5)

    # ── Recall ────────────────────────────────────────────
    axes[1, 1].plot(epocas, history['val_recall'], 'y-', label='Validation')
    axes[1, 1].set_title('Recall (Sensitivity)')
    axes[1, 1].set_xlabel('Epochs')
    axes[1, 1].set_ylabel('Recall')
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].legend()
    axes[1, 1].grid(True, linestyle='--', alpha=0.5)

    # ── F1 + Precision + Recall together ──────────────────
    axes[1, 2].plot(epocas, history['val_f1'],        'g-', label='F1')
    axes[1, 2].plot(epocas, history['val_precision'],  'm--', label='Precision')
    axes[1, 2].plot(epocas, history['val_recall'],     'y:',  label='Recall')
    axes[1, 2].set_title('F1 / Precision / Recall')
    axes[1, 2].set_xlabel('Epochs')
    axes[1, 2].set_ylim(0, 1)
    axes[1, 2].legend()
    axes[1, 2].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()