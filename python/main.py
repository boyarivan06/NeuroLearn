from PIL import Image
from neuro_lib.net import Net
def img_to_data(img):
    pix = img.load()
    res = []
    for x in range(img.size[0]):
        for y in range(img.size[1]):
            res.append((pix[x, y][0] + pix[x, y][1] + pix[x, y][2])/3/255)
    return res

images = [Image.open("img/1.png"), Image.open("img/2.png"), Image.open("img/3.png"), Image.open("img/4.png"),Image.open("img/another/1_.png"),Image.open("img/another/2_.png"),Image.open("img/another/3_.png"),Image.open("img/another/4_.png")]

targets = [[1,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1], [1,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1]]
data = [img_to_data(img) for img in images]
img_net = Net(inputs_count=len(data[0]), hidden_layers_count=1, neurons_per_layer=10, outputs_count=4, learning_rate=1)
for i in range(100000):
    mst = img_net.learn(data[i%4], targets[i%4])
    if i % 1000 == 0:
        print(f"epoch {i}, MST = {mst}")
print("----- SECOND DATASET -----")

images = [Image.open("img/another/1_.png"), Image.open("img/another/2_.png"), Image.open("img/another/3_.png"), Image.open("img/another/4_.png")]

data = [img_to_data(img) for img in images]
for i in range(4):
    print(f"{i+1} -> {img_net.run(data[i])}")

