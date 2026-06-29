import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import numpy as np
import yaml

class ScheduleOptimizerModel:
    """Neural network model for work schedule optimization."""
    
    def __init__(self, config_path='config/config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model = self._build_model()
        self.history = None
    
    def _build_model(self):
        """
        Build neural network architecture.
        
        Architecture:
        - Input layer: 24-hour sequence of regulation metrics
        - Hidden layers: Dense layers with dropout for regularization
        - Output layer: 5-dimensional regulation prediction
        """
        cfg = self.config['model']
        arch = cfg['architecture']
        
        model = models.Sequential([
            layers.Input(shape=(24, arch['input_features'])),
            layers.LSTM(64, activation=arch['activation'], return_sequences=True),
            layers.Dropout(arch['dropout_rate']),
            layers.LSTM(32, activation=arch['activation']),
            layers.Dropout(arch['dropout_rate']),
            layers.Dense(128, activation=arch['activation']),
            layers.Dropout(arch['dropout_rate']),
            layers.Dense(64, activation=arch['activation']),
            layers.Dropout(arch['dropout_rate']),
            layers.Dense(32, activation=arch['activation']),
            layers.Dense(arch['output_features'], 
                        activation=arch['output_activation'])
        ])
        
        return model
    
    def compile(self):
        """Compile model with specified optimizer and loss."""
        cfg = self.config['model']['training']
        
        optimizer = keras.optimizers.Adam(learning_rate=cfg['learning_rate'])
        
        self.model.compile(
            optimizer=optimizer,
            loss=cfg['loss_function'],
            metrics=['mae', 'mse']
        )
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        Train the model.
        
        Args:
            X_train: Training input sequences
            y_train: Training target values
            X_val: Validation input sequences
            y_val: Validation target values
        """
        cfg = self.config['model']['training']
        
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=cfg['early_stopping_patience'],
                restore_best_weights=True
            )
        ]
        
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        self.history = self.model.fit(
            X_train, y_train,
            epochs=cfg['epochs'],
            batch_size=cfg['batch_size'],
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def predict_regulation(self, sequence):
        """
        Predict regulation profile for next time period.
        
        Args:
            sequence: 24-hour sequence of regulation metrics
        
        Returns:
            Predicted regulation values [energy, focus, motivation, physical, mental]
        """
        if len(sequence.shape) == 2:
            sequence = np.expand_dims(sequence, axis=0)
        
        return self.model.predict(sequence, verbose=0)
    
    def get_model_summary(self):
        """Print model architecture summary."""
        return self.model.summary()
    
    def save(self, path='models/schedule_optimizer.h5'):
        """Save trained model."""
        self.model.save(path)
    
    def load(self, path='models/schedule_optimizer.h5'):
        """Load trained model."""
        self.model = keras.models.load_model(path)
