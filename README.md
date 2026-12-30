# Stampify

**Layer textures and materials straight onto your meshes in Blender.**

Stampify is a Blender add-on for decal-style surface texturing. Pick an image or a material, click where you want it, then stretch, rotate and crop it right on the model. Every placement is its own editable layer, and the whole stack can be baked into your object's material when you're done.

**Requires Blender 4.5 or newer.**

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Features](#features)
- [Controls](#controls)
- [License](#license)

## Installation

1. Download the Stampify `.py` file.
2. In Blender, open **Edit > Preferences > Add-ons**.
3. Open the drop-down menu in the top right, choose **Install from Disk**, and select the `.py` file.
4. Enable **Stampify**.
5. In the 3D Viewport, press **N** and open the **Stampify** tab.

## Quick start

1. Right-click inside the **Textures** list and choose **Import Textures**.
2. Right-click a texture and choose **Add to Mesh**.
3. Click the spot on your model where you want it.
4. Drag the blue handles to fit it.
5. Open the **Bake** panel and press **Bake Layers to Material**.

## Features

### Click to place

Choose **Add to Mesh**, then click anywhere on a mesh to place the texture or material centred on that spot. **Shift-click** places several copies in a row. The viewport switches to Texture colour in Solid view, so you see the result immediately.

**New Layer Size** sets how big new layers are, relative to the object's largest side.

### Handles on the surface

Edit the selected layer directly on your model:

- **Corner dots** stretch one corner.
- **Edges** move a whole side, including the parts that fold around the mesh.
- **Drag inside the layer** to move it.
- **Ctrl + drag** rotates it, or type an exact angle in **Rotation**.
- **Shift + drag** gives fine control.

### Snapping

- **Snap Handles to Surface** keeps handles on the mesh.
- **Snap to Vertices** catches nearby visible vertices.
- **Snap to Edges** lets corner dots and the layer's centre catch nearby visible edges.

### Wrapping and projection

Choose how each layer sits on the geometry:

| Mapping | What it does |
| --- | --- |
| **Auto** | Projects over holes and steps, and otherwise wraps around corners |
| **Wrap** | Follows the surface around its edges and corners |
| **Project** | Lays the image straight over holes, steps and raised parts |

Layers also update to follow the mesh after you edit its geometry.

### Layer appearance

- **Blend modes:** Mix, Multiply, Overlay, Screen, Add, Darken, Lighten and Color
- **Opacity**
- **Flip X** and **Flip Y**

### Tiling

Turn on **Tile** to repeat a texture or material inside a layer, then adjust the tile size, offset and rotation.

### Cropping

Right-click a layer and choose **Crop**. Drag the red rectangle to pick the part you want, then press **Enter** to apply or **Esc** to cancel. **Reset Crop** brings back the full image.

### Layer management

- Select a layer from the list, or click it on the mesh.
- Double-click a layer to rename it.
- Show or hide layers with the eye icon.
- **Shift-click** to select several layers.
- Right-click to rename, duplicate, reorder, delete or edit a layer's material.
- Group layers, then collapse, hide, rename or move the whole group.

Layers and groups are saved in your `.blend` file.

### Texture library

- Import PNG, JPG, TGA, BMP, TIFF, WebP and EXR images.
- **Import Folder** keeps your folder structure (up to 500 images at a time).
- Organise textures into groups, and search them by name.
- Adjust **Thumbnail Size**, and scroll the list with the mouse wheel.
- **Refresh All** reloads textures from disk and updates materials and layers.

### Material library

- Add materials that already exist in your file with **Add Project Material**.
- Group, rename, search and resize them just like textures.
- Tweak the selected material in the **Edit Material** panel, or open it in the Shader Editor.
- Swap the material on any material layer at any time.

### Solid View preview

See your layers without switching to Material Preview. Set the preview resolution from 512 up to 4096 pixels: lower is faster, higher is sharper.

### Baking

- Bake all visible layers into images that are plugged into the material and packed into the `.blend` file.
- Choose a preset from 512 to 8192 pixels, or set a custom width and height.
- With material layers on a Principled BSDF, Stampify bakes **Color, Roughness, Metallic and Normal** maps.
- If the mesh has no suitable UV map, one is created for you.
- **Undo Last Bake** brings the layers back for editing.

## Controls

| Action | Control |
| --- | --- |
| Open a menu | Right-click a layer (mesh or list), or a library item or empty space |
| Stretch a corner or side | Drag a blue dot or edge |
| Move a layer | Drag inside it |
| Rotate | Ctrl + drag |
| Precision | Shift + drag |
| Place several | Shift-click while applying |
| Select several | Shift-click in a list |
| Rename | Double-click |
| Cancel placing | Esc or right-click |
| Deselect | Right-click elsewhere in the viewport |

## License

Stampify is licensed under **GPL-3.0-or-later**.
