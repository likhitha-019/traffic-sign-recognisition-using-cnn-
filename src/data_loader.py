import tensorflow as tf

def get_data_generators(train_dir, test_dir, img_size=(32, 32), batch_size=32):
    datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1/255.0,
        validation_split=0.2,
        rotation_range=10,
        zoom_range=0.1,
        shear_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1
    )
    
    train_generator = datagen.flow_from_directory(
        train_dir, target_size=img_size, batch_size=batch_size,
        class_mode='categorical', subset='training', shuffle=True
    )
    
    val_generator = datagen.flow_from_directory(
        train_dir, target_size=img_size, batch_size=batch_size,
        class_mode='categorical', subset='validation', shuffle=True
    )
    
    test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1/255.0)
    test_generator = test_datagen.flow_from_directory(
        test_dir, target_size=img_size, batch_size=batch_size,
        class_mode='categorical', shuffle=False
    )
    
    return train_generator, val_generator, test_generator
