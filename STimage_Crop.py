import sys
import os
from typing import List, Dict
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm

Image.MAX_IMAGE_PIXELS = None
home_dir = './data/STimage-1K4M'

def check_image_all(path, slide, tech):
    temp_image = Image.open(f'{path}/image/{slide}.png')
    temp_image = temp_image.convert('RGB')
    coord = pd.read_csv(f'{path}/coord/{slide}_coord.csv')
    r = coord.r[0] # radius
    plt.clf()
    plt.imshow(temp_image)
    for i in range(len(coord.index)):
        yaxis = coord.yaxis[i]
        xaxis = coord.xaxis[i]
        plt.plot([xaxis-r, xaxis+r], [yaxis-r, yaxis-r], c='lime', alpha=0.5)
        plt.plot([xaxis-r, xaxis+r], [yaxis+r, yaxis+r], c='lime', alpha=0.5)
        plt.plot([xaxis-r, xaxis-r], [yaxis-r, yaxis+r], c='lime', alpha=0.5)
        plt.plot([xaxis+r, xaxis+r], [yaxis-r, yaxis+r], c='lime', alpha=0.5)
    output_dir = f'./data-processed-workflow/STimage-1K4M/check_image_all/{tech}'
    os.makedirs(output_dir, exist_ok=True)
    plt.axis('off')
    plt.axis([coord.xaxis.min()-r*2, coord.xaxis.max()+r*2, coord.yaxis.max()+r*2, coord.yaxis.min()-r*2])
    plt.savefig(f'{output_dir}/{slide}.png', dpi=100, bbox_inches='tight', pad_inches=0)
    plt.close()

def crop_image_all(path, slide, tech):
    temp_image = Image.open(f'{path}/image/{slide}.png')
    temp_image = temp_image.convert('RGB')
    coord = pd.read_csv(f'{path}/coord/{slide}_coord.csv')
    r = coord.r[0]
    unique_r_values = set()
    output_dir = f'./data-processed-workflow/STimage-1K4M/crop/{tech}'
    os.makedirs(output_dir, exist_ok=True)
    for i in range(len(coord.index)):
        yaxis = coord.yaxis[i]
        xaxis = coord.xaxis[i]
        spot_name = coord.iloc[i, 0]
        unique_r_values.add(round(r))
        temp_image_crop = temp_image.crop((xaxis-r, yaxis-r, xaxis+r, yaxis+r))
        temp_image_crop.save(f"{output_dir}/{spot_name}.png")

def main():
    meta = pd.read_csv(f'{home_dir}/meta/meta_all_gene02122025.csv', sep=',', encoding='utf-8')
    techs_of_interest = ["ST", "Visium", "VisiumHD"]
    available_spots = {tech: 0 for tech in techs_of_interest}

    for index in tqdm(range(len(meta))):
        slide = meta.slide[index]
        tech = meta.tech[index]
        if tech in techs_of_interest:
            path = f'{home_dir}/{tech}/'
            coord = pd.read_csv(f'{path}/coord/{slide}_coord.csv')
            if tech == "VisiumHD":
                num_spots = len(coord[coord.r > 8])
            elif tech == "Visium":
                num_spots = len(coord[coord.r > 32])
            elif tech == "ST":
                num_spots = len(coord[coord.r > 64])
            available_spots[tech] += num_spots
            if num_spots > 0:
                check_image_all(path, slide, tech)
                crop_image_all(path, slide, tech)

    print("Available spots for each tech:")
    for tech, count in available_spots.items():
        print(f"{tech}: {count}")

if __name__ == "__main__":
    main()
