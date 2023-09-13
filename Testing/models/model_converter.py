from tf2cv.model_provider import get_model as tf2cv_get_model


import tensorflow as tf

# Load the model from the HDF5 file
h5_model_path = '/home/andreas/PycharmProjects/pythonProject2/Testing/models/lwopenpose2d_mobilenet_cmupan_coco-3999-626b66cb.tf2.h5'  # Replace with the path to your .h5 model file

net = tf2cv_get_model("lwopenpose2d_mobilenet_cmupan_coco", pretrained=True, data_format="channels_last")
#x = tf.random.normal((1, 512, 512, 3))
#y_net = net(x)
#print(y_net.shape)

model = net
net.predict(tf.random.normal((1, 368, 432, 3)))
print(net.decoder)

# Convert the model to TensorFlow Lite format
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save the converted model to a .tflite file
tflite_model_path = 'converted_model.tflite'  # Replace with the desired path for the .tflite model
with open(tflite_model_path, 'wb') as f:
    f.write(tflite_model)

print('Model converted and saved to', tflite_model_path)