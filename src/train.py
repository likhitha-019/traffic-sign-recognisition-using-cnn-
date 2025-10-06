from src.model import build_cnn

def train_model(train_gen, val_gen, input_shape, num_classes, epochs=15):
    model = build_cnn(input_shape=input_shape, num_classes=num_classes)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    history = model.fit(train_gen, epochs=epochs, validation_data=val_gen)
    return model, history
