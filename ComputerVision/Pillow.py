# load and show an image with Pillow
from PIL import Image
# load the image 
image = Image.open("C:\\Users\\BITS\\GitHub\\ComputerVision\\Sydney-Opera-House.jpg") 
# summarize some details about the image 
print(image.format) 
print(image.mode) 
print(image.size) 
image.show()
# load and display an image with Matplotlib 
from matplotlib import image
import matplotlib.pyplot as plt
# load the image as pixel arrays
data = image.imread("C:\\Users\\BITS\\GitHub\\ComputerVision\\Sydney-Opera-House.jpg")
# summarize shape of the pixel array
print(data.shape)
print(data.dtype)
#display the array of pixels as an image
plt.imshow(data)
plt.show()
# example of saving a grayscale version of a loaded image 
from PIL import Image 
# load the image 
image = Image.open("C:\\Users\\BITS\\GitHub\\ComputerVision\\Sydney-Opera-House.jpg") 
# convert the image to grayscale 
gs_image = image.convert(mode="L") 
# save in jpeg format 
gs_image.save("C:\\Users\\BITS\\GitHub\\ComputerVision\\Sydney-Opera-House-Grayscale.jpg") 
# load the image again and show it 
image2 = Image.open("C:\\Users\\BITS\\GitHub\\ComputerVision\\Sydney-Opera-House-Grayscale.jpg") 
# show the image 
image2.show()
# create a thumbnail of an image from PIL import Image 
# load the image 
image = Image.open("C:\\Users\\BITS\\GitHub\\ComputerVision\\Sydney-Opera-House.jpg") 
# report the size of the image 
print(image.size) 
# create a thumbnail and preserve aspect ratio 
image.thumbnail((100,100)) 
# report the size of the modified image 
print(image.size) 
# show the image 
image.show()