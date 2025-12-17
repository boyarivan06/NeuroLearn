from neuro_lib.net import Net
from PIL import Image

net = Net(8,1,8,1,1)
data = []
targets = []
for i in range(2**8):
    s = bin(i)[2:].zfill(8)
    data.append([int(char) for char in s])
    while "11" in s:
        s = s.replace("11", "1")
    targets.append([int(s.count("1") == 2)])
gif_list = []
for epoch in range(10000 ):
    net.learn(data[epoch%len(data)], targets[epoch%len(targets)])
    res = Image.new("RGB", (64,64))
    pixels = res.load()
    max_w = max([max([net.layers[1][y].inputs[i].weight for i in range((8))]) for y in range(8)])
    min_w = min([min([net.layers[1][y].inputs[i].weight for i in range((8))]) for y in range(8)])
    for x in range(8):
        for y in range(8):
            for i in range(8):
                for j in range(8):
                    pixels[x*8 + i,y*8+j] = tuple([int(net.layers[1][y].inputs[x].weight) * 255 // int(max_w-min_w+1) for _ in range(3)])
    #gif_list.append(res)
# gif_list[0].save(
#     'res.gif',
#     save_all=True,
#     append_images=gif_list[1:],
#     duration=40,
#     loop=0
# )
    res.save(f"res/{epoch}.jpg", "JPEG")

print(sum([net.run(data[i])[0]-targets[i][0] for i in range(len(data))])/len(data))