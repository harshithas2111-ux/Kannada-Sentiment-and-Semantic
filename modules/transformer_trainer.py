import os
import torch

from torch.optim import AdamW
from torch.nn import CrossEntropyLoss
from transformers import get_linear_schedule_with_warmup

from modules.transformer_model import KannadaTransformerModel


class TransformerTrainer:

    def __init__(
        self,
        epochs=3,
        learning_rate=2e-5,
        warmup_ratio=0.1
    ):

        self.epochs = epochs
        self.learning_rate = learning_rate
        self.warmup_ratio = warmup_ratio

        # Load Transformer
        self.transformer = KannadaTransformerModel()

        self.model = self.transformer.get_model()
        self.device = self.transformer.get_device()

    def _calculate_class_weights(self, train_loader):

        print("\nCalculating class weights...")

        negative_count = 0
        positive_count = 0

        for batch in train_loader:

            labels = batch["labels"]

            negative_count += (labels == 0).sum().item()
            positive_count += (labels == 1).sum().item()

        total = negative_count + positive_count

        # Balanced class weights
        negative_weight = total / (2 * negative_count)
        positive_weight = total / (2 * positive_count)

        weights = torch.tensor(
            [
                negative_weight,
                positive_weight
            ],
            dtype=torch.float
        ).to(self.device)

        print(f"Negative samples: {negative_count}")
        print(f"Positive samples: {positive_count}")

        print(
            f"Negative class weight: "
            f"{negative_weight:.4f}"
        )

        print(
            f"Positive class weight: "
            f"{positive_weight:.4f}"
        )

        return weights

    def train(self, train_loader):

        print("\nStarting improved Transformer training...")

        # Calculate class weights
        class_weights = self._calculate_class_weights(
            train_loader
        )

        # Weighted loss
        loss_function = CrossEntropyLoss(
            weight=class_weights
        )

        # Optimizer
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=0.01
        )

        # Total training steps
        total_steps = (
            len(train_loader) * self.epochs
        )

        warmup_steps = int(
            total_steps * self.warmup_ratio
        )

        # Learning-rate scheduler
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        history = []

        for epoch in range(self.epochs):

            self.model.train()

            total_loss = 0.0
            correct = 0
            total = 0

            print(
                f"\nEpoch {epoch + 1}/{self.epochs}"
            )

            for batch_index, batch in enumerate(
                train_loader
            ):

                input_ids = batch["input_ids"].to(
                    self.device
                )

                attention_mask = batch[
                    "attention_mask"
                ].to(self.device)

                labels = batch["labels"].to(
                    self.device
                )

                # Clear previous gradients
                optimizer.zero_grad()

                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )

                # Calculate weighted loss
                loss = loss_function(
                    outputs.logits,
                    labels
                )

                # Backpropagation
                loss.backward()

                # Prevent excessively large gradients
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=1.0
                )

                # Update model
                optimizer.step()

                # Update learning rate
                scheduler.step()

                total_loss += loss.item()

                # Training accuracy
                predictions = torch.argmax(
                    outputs.logits,
                    dim=1
                )

                correct += (
                    predictions == labels
                ).sum().item()

                total += labels.size(0)

                if (batch_index + 1) % 25 == 0:

                    print(
                        f"Batch {batch_index + 1}/"
                        f"{len(train_loader)} | "
                        f"Loss: {loss.item():.4f}"
                    )

            average_loss = (
                total_loss / len(train_loader)
            )

            training_accuracy = (
                correct / total
            )

            history.append({
                "loss": average_loss,
                "accuracy": training_accuracy
            })

            print(
                f"\nEpoch {epoch + 1} completed"
            )

            print(
                f"Average Loss: "
                f"{average_loss:.4f}"
            )

            print(
                f"Training Accuracy: "
                f"{training_accuracy * 100:.2f}%"
            )

        # Create model directory
        os.makedirs(
            "models/kannada_transformer",
            exist_ok=True
        )

        # Save trained model
        self.model.save_pretrained(
            "models/kannada_transformer"
        )

        print(
            "\nImproved Transformer model "
            "saved successfully!"
        )

        return history