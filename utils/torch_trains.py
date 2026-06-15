import torch
from torchvision import models
from torch.utils.data import DataLoader
from tqdm.notebook import tqdm
import torch.nn as nn
import time
import copy
from sklearn.metrics import f1_score, precision_score, recall_score


def train_loop(
        model:models,
        train_loader: DataLoader,
        test_loader: DataLoader,
        num_epochs: int,
        optimizer: nn,
        criterion: nn,
        patience: int,
        scheduler = None
        ):
    epochs_no_improve = 0
    best_model_weights = None
    best_val_loss = float('inf')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Diccionarios para guardar el historial y poder graficar el rendimiento después
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss':   [], 'val_acc':   [],
        'val_f1':     [], 'val_precision': [], 'val_recall': []
    }

    epoch_bar = tqdm(range(num_epochs), desc="Entrenamiento", unit="época")

    for epoch in epoch_bar:
        inicio_epoca = time.time()

        # ==========================================
        #           FASE DE ENTRENAMIENTO
        # ==========================================
        model.train()
        running_loss = 0.0
        running_corrects = 0
        total_train_muestras = 0

        batch_bar = tqdm(train_loader,
                         desc=f"  Época {epoch+1}/{num_epochs} [train]",
                         leave=False,        # desaparece al terminar cada época
                         unit="batch",
                         ncols=80)           # más pequeña que la barra de épocas

        for inputs, labels in batch_bar:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            total_train_muestras += inputs.size(0)

            # Actualizar info del batch en tiempo real
            batch_bar.set_postfix(loss=f"{loss.item():.4f}")

        epoch_train_loss = running_loss / total_train_muestras
        epoch_train_acc = running_corrects.double() / total_train_muestras

        # ==========================================
        #            FASE DE VALIDACIÓN
        # ==========================================
        model.eval()
        running_val_loss = 0.0
        running_val_corrects = 0
        total_val_muestras = 0
        all_preds  = []
        all_labels = []

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                running_val_loss += loss.item() * inputs.size(0)
                running_val_corrects += torch.sum(preds == labels.data)
                total_val_muestras += inputs.size(0)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        epoch_val_loss = running_val_loss / total_val_muestras
        epoch_val_acc = running_val_corrects.double() / total_val_muestras
        val_f1        = f1_score(all_labels, all_preds, average='binary')
        val_precision = precision_score(all_labels, all_preds, average='binary')
        val_recall    = recall_score(all_labels, all_preds, average='binary')

        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc.item())
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc.item())
        history['val_f1'].append(val_f1)
        history['val_precision'].append(val_precision)
        history['val_recall'].append(val_recall)

        # Reducir LR a la mitad si val_loss no mejora en PATEINCE épocas
        if scheduler is not None:
            scheduler.step(epoch_val_loss)  # supervisar lr,

        # ----------- early stop ------------
        if epoch_val_loss < best_val_loss - 1e-4:
            best_val_loss = epoch_val_loss
            epochs_no_improve = 0
            best_model_weights = copy.deepcopy(model.state_dict())
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping en época {epoch}")
                model.load_state_dict(best_model_weights)  # restaurar mejor modelo
                break

        tiempo_epoca = time.time() - inicio_epoca

        # Actualizar la barra de épocas con el resumen de la época
        epoch_bar.set_postfix({
            "t_loss": f"{epoch_train_loss:.4f}",
            "t_acc":  f"{epoch_train_acc*100:.1f}%",
            "v_loss": f"{epoch_val_loss:.4f}",
            "v_acc":  f"{epoch_val_acc*100:.1f}%",
            "s":      f"{tiempo_epoca:.1f}s",
        })



    return history


