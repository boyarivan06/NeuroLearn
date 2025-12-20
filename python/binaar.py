from neuro_lib.net import Net
from PIL import Image
import numpy as np

net = Net(8, 1, 8, 1, 0.5)
data = []
targets = []

for i in range(2 ** 8):
    s = bin(i)[2:].zfill(8)
    data.append([int(char) for char in s])
    while "11" in s:
        s = s.replace("11", "1")
    targets.append([int(s.count("1") == 2)])

gif_list = []

for epoch in range(10000):
    net.learn(data[epoch % len(data)], targets[epoch % len(targets)])

    if epoch % 100 == 0:
        weights = []
        for y in range(net.neurons_per_layer):
            row_weights = []
            for x in range(net.inputs_count):
                weight = net.layers[1][y].inputs[x].weight
                row_weights.append(weight)
            weights.append(row_weights)

        weights_array = np.array(weights)

        w_min = weights_array.min()
        w_max = weights_array.max()

        if w_max - w_min > 0:
            normalized_weights = (weights_array - w_min) / (w_max - w_min)
        else:
            normalized_weights = weights_array * 0 + 0.5

        img_width = net.inputs_count * 8
        img_height = net.neurons_per_layer * 8

        res = Image.new("RGB", (img_width, img_height))
        pixels = res.load()

        for x in range(net.inputs_count):
            for y in range(net.neurons_per_layer):
                value = int(normalized_weights[y, x] * 255)
                color = (value, value // 2, 255 - value)

                for i in range(8):
                    for j in range(8):
                        pixel_x = x * 8 + i
                        pixel_y = y * 8 + j

                        if pixel_x < img_width and pixel_y < img_height:
                            pixels[pixel_x, pixel_y] = color

        gif_list.append(res)
        print(f"Эпоха {epoch}: сохранен кадр, размеры {img_width}x{img_height}")

if len(gif_list) > 0:
    print(f"Сохранение GIF с {len(gif_list)} кадрами...")
    gif_list[0].save(
        'res.gif',
        format="GIF",
        save_all=True,
        append_images=gif_list[1:],
        duration=200,
        loop=0
    )
    print(f"Сохранен GIF с {len(gif_list)} кадрами")
else:
    print("Нет кадров для сохранения")


print("\nПроверка результатов:")
errors = []
for i in range(min(10, len(data))):
    output = net.run(data[i])[0]
    target = targets[i][0]
    error = abs(output - target)
    errors.append(error)

    if i < 5:
        print(f"Пример {i}: вход {data[i]}, цель {target}, выход {output:.4f}, ошибка {error:.4f}")

print(f"\nМаксимальная ошибка: {max(errors):.4f}")
print(f"Средняя ошибка: {sum(errors) / len(errors):.4f}")
