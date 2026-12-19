# Blender Add-on for PSO2

This integrates the model import/export functions of [Aqua-Library](https://github.com/Shadowth117/PSO2-Aqua-Library) into Blender.

## Installation

The 2.10.1 ZIP supports Windows x64. Apple Silicon users can download the [previous macOS release](https://github.com/gesori-pro/blender_pso2_tools/releases/tag/build-20261010-hotfix).

1. Install the [.NET Runtime 9.0](https://dotnet.microsoft.com/en-us/download/dotnet/9.0) or newer for Windows x64.
2. Download the Windows extension ZIP from [Releases](https://github.com/gesori-pro/blender_pso2_tools/releases).
3. In Blender, go to **Edit > Preferences > Add-ons**.
4. Click the down arrow in the upper-right corner and select **Install from Disk...**.
5. Select the .zip file you downloaded.
6. Make sure **PSO2 Tools** is checked in the add-ons list.
7. Expand **PSO2 Tools** and make sure **Path to pso2_bin/data** is correct. If not, set it to point to your game's install directory.

Blender 4.4 or newer is required.

When upgrading, close Blender before replacing the extension, then restart and re-import your model. Loaded .NET libraries cannot be reliably replaced in an already running Blender process.

## Usage

### Import

**Files > Import > PSO2 Model Search** opens a window to find an import items by name. Currently only character model items can be searched.

**Files > Import > PSO2 ICE Archive** imports models and textures from an ICE archive. If the file name matches a known item, settings such as color mapping are automatically read from that item.

**Files > Import > PSO2 AQP (.aqp)** imports from the `.aqp` model format. If an `aqn` skeleton file of the same name exists, it is also imported, as are any `.dds` textures in the same folder. If the file name matches a known item, settings such as color mapping are automatically read from that item.

For models that get their textures from other items, such as innerwear textures on basewear items, or eye/eyebrow/eyelash textures on faces, import the item with the textures first, then import the model, and it will automatically find the correct textures. If you import in the wrong order, you can go to Blender's **Shading** tab, select an object, then assign any missing textures in the shader editor area.

If an NGS model uses skin textures, they will automatically be imported. You can change which textures to use in the add-on preferences.

**Files > Import > PSO2 Character (.fnp/.mhp/...)** reads a character file saved by the game or the Character Creator and reshapes the imported model's skeleton to match, along with its skin, hair, and outfit colors. Import the model first, then the character file. All eight body types are accepted, in file versions 10 through 16, so both current live characters and older saves work.

The proportions the game applies to an outfit depend on the outfit itself, so the result matches what you see in game rather than a generic body.

Color-variant outfit IDs are resolved to their CMX base models when there is no exact model entry. Empty outfit slots are skipped, and linked outerwear is looked up in the outerwear catalog.

**File > Import > PSO2 Character - Full, with face (.fnp)** loads the saved accessories by default. Clear **Accessories** to skip them. The import report shows how many occupied slots produced models. Effects without a mesh can be skipped, and placement is still experimental. **Body / Outfit** includes both body paints and innerwear in the saved layer order.

**Files > Import > PSO2 AQM (.aqm)** loads a motion onto the imported armature as an action.

Shape adjusts - the extra per-outfit tweak the game applies on top of the body proportions - are loaded from **Scene > PSO2 Appearance > Shape Adjust**, alongside the sliders that edit them, rather than from the import menu.

### Facial customization (static Blender poses)

Import the full character with **Body Proportions** enabled. Select its NGS face rig or a mesh bound to it and open **Scene > PSO2 Face Customization**. The saved expression is ready to edit. For a standalone face, use **Load Face Customization** with a matching character file. A fresh full import also sets up the matching teeth and shared-bone eyelash accessories.

The full importer uses the NGS part's own `_fig.aqm` for ears, horns and bangs with **Body Proportions** enabled. Parts without matching keys keep their original shape. If a hair archive also contains distance models, the character uses the full model. You can still import all versions separately. Left and right eyes and tears follow the saved eye choices. **Colours** includes skin gloss and eyebrow density.

Each full import groups its own collision sources for hair and clothing. Import each character separately to keep the physics previews independent. Older scenes and standalone parts still use scene-wide lookup.

The editor resolves shared motions through the game's FACE and FCMN records. It reads 10 presets in V10-V15 and 11 in V16. Up to 55 controls include face proportions, separate left and right expressions, vowels, tongue, lips, teeth, jaw, lashes, eye shadow, common eye size and per-expression iris size. Missing fields are hidden. Unsupported motion controls are disabled, and a range beside a slider indicates that only one direction has an endpoint.

V16 **Pupil Shape** adjusts the two eye texture axes around the iris centre. **Lip Sync Strength** controls the blend toward the sound selected in **Vowel Preview**. The preview starts off and leaves the saved mouth pose intact. It does not read audio. Restoring or resetting the expression stops the preview.

**Restore Saved Expression** restores the current preset without losing common adjustments. **Neutral Sliders** zeros editable weights on that preset and common sliders. **Restore Previous Face** returns to the pre-load pose and eye mapping. On imported single-user face rigs, connected joints with translation keys may be unlocked without changing the rest transforms. This static editor leaves actions and vertex weights alone and does not write character files. Use a static copy when an action or NLA track is active.

The importer applies each NGS face's resting eye angle from CMX alongside the saved eye position. Expression changes recompute this angle from the original pose. To refresh a previously imported face, switch expressions and switch back. The static pose does not track the camera.

### Export

**Files > Export > PSO2 AQP (.aqp)** exports the model back to an `.aqp` file.

Reimport the original AQP or ICE to enable **Preserve original AQP**. The default export keeps the native Classic or NGS layout, triangle strips, repeated faces, materials, skin weights and original AQN. It supports vertex movement and edits to existing UVs that keep the same seams. Select all meshes of one model and enable **Selected Objects** when working with several accessories. The exporter checks its staged files before replacing any output.

For separate LOD files in a single ICE, **Model LOD** can export all included levels as separate files or just one. **Overwrite additional LOD files** protects the sibling paths by default. For an AQP containing multiple models, choose **LOD inside AQP** on import. **Each included LOD** saves the edited level in the original package while preserving the other levels. Choose the matching level number on export to extract just that level from a combined base AQP.

For topology, rig, weight or material changes, disable **Preserve original AQP** and select **Classic** or **NGS** to rebuild. This creates a new single-model layout for each exported file. Rebuilds cannot recover duplicate faces lost on import or retain unseen internal levels. The AQN overwrite option is independent of AQP replacement. An incompatible existing skeleton blocks the export.

For accessories, clothing and other player models, import the original archive with **PSO2 ICE Archive**. In **Export AQP**, keep **Preserve original AQP** enabled and select **Repack original ICE**. Save to a different folder. The exporter writes your AQP and a copy of the ICE with its original filename, including extensionless hashes. It replaces only the exported AQP members. The original AQN, textures, physics and animations stay inside the ICE. No separate AQN is written.

Choose **Model LOD** to limit which separate AQP members are updated. When repacking, an embedded LOD always stays inside its complete AQP. The exporter checks the original ICE against its import hash, verifies all members after packing and saves the files together. Enable **Overwrite previous ICE exports** to replace a prior output. Reimport the source ICE after an update, or for scenes created before this option was available. Skeleton changes requiring a new AQN need a separate model export.

For a static NGS map, import one of the three original LOD ICE files with **PSO2 ICE Archive**. Keep all three originals in place with their original hashes or `ob_XXXX_XXXX_l1.ice` through `_l3.ice` names. Read-only sources work. Enable **Repack LOD 1-3 ICE files** in the AQP exporter and choose a separate writable folder. The exporter writes one AQP and three ICEs and verifies each archive before replacing any previous output.

If the original LODs use different geometry, enable **Use this mesh for all LODs** to use the edited model at every distance. This can increase the amount of geometry drawn at a distance. The exporter checks compatibility and keeps the original internal model name for each level. AQN, TXL and texture files stay in their respective archives. **Overwrite previous ICE exports** only applies to the output folder.

**Apply Shape Keys**, under **Geometry**, is on by default. It writes the
current shape-key mix into the exported vertices. It respects partial values,
muted keys and vertex-group masks. The mesh and its editable shape keys stay
unchanged in Blender. Set the values you want before exporting; this works
with any mesh and key names and with **Apply Modifiers** on or off.

AQP stores the resulting mesh shape, not editable shape keys or shape-key
animation. Export again with different values to make another variation.
Turning **Apply Shape Keys** off keeps the previous export behavior.

By default, this will only write a matching `.aqn` file if it does not already exist. Check **Overwrite .aqn** to overwrite any existing file.

**Ignore Pose** is on by default and exports the skeleton as the model import left it. Without it, a body shape or animation frame sitting in the pose is written into the model, and since the file comes out the same size either way there is nothing to notice. It does nothing unless a character file has been applied, so plain model round trips are unaffected.

**Files > Export > PSO2 AQM (.aqm)** saves the armature's animation as a motion file, one key per frame.

Apply the body shape to the rest pose first (see below). A body shape left in the pose gets written into the motion, which is not what game motion files contain.

**Files > Export > PSO2 Shape Adjust (\_sa.aqm)** saves the current slider values as a shape-adjust motion that the game can load.

### Preferences

Go to **Edit > Preferences > Add-ons > PSO2 Tools** to edit the extension's settings.

| Setting                 | Description                                                      |
| ----------------------- | ---------------------------------------------------------------- |
| Path to pso2_bin/data   | Path to `pso2_bin/data` inside the game's install directory      |
| Hide armature on import | Automatically hide the armature object when importing a model    |
| Debug logging           | If enabled, debugging messages are written to the system console |
| Default Muscularity     | Default value for **Muscularity** scene property                 |
| Default T1 Skin Texture | Skin texture to import for T1 models                             |
| Default T2 Skin Texture | Skin texture to import for T2 models                             |
| Import Colors           | Default values for the color scene properties                    |

### Scene Properties

In the **Properties** area, go to the **Scene** tab. Two panels will appear here once a model has been imported:

#### PSO2 Appearance

| Property       | Description                                             |
| -------------- | ------------------------------------------------------- |
| Hide Innerwear | Hides the innerwear layer on skin materials             |
| Muscularity    | Adjusts the mix between skin textures on skin materials |
| Colors         | The color channels used by PSO2 materials               |
| Shape Adjust   | Sliders for editing the body shape                      |

##### Shape Adjust

These sliders edit the body the same way the in-game customization does, in scale, position, and rotation around 1.0, for the breasts, clavicles, thighs, hips, and pelvis. **Export AQM** writes the result as a shape-adjust motion; **Load AQM** reads one back in.

A Blender skeleton has two layers: the rest pose the mesh is built on, and a pose on top of it. The sliders write the body shape into the pose, and animations use that same pose, so importing a motion overwrites the shape and exporting one bakes the shape into the motion.

**Apply Shape to Rest Pose** moves the shape down into the skeleton itself and leaves the pose free for animation, which is how the game works: proportions reshape the skeleton, motions play on top of it. The usual order of work is:

1. Import a model, then a character file.
2. Adjust the sliders.
3. Export the shape adjust motion, if you are making one.
4. **Apply Shape to Rest Pose.**
5. Import or export animations.

Step 4 changes mesh data permanently and the sliders can no longer edit the shape afterwards, so re-import the character file if you need to change it. The panel warns you whenever a shape is sitting in the pose, and the **How This Works** section repeats this summary in Blender.

#### PSO2 Ornaments

Clicking the buttons here will show or hide meshes that are associated with toggleable ornaments.

### Working With Aqua-Toolset

The import/export functions of this add-on combine the FBX import/export from [Aqua-Toolset](https://github.com/Shadowth117/Aqua-Toolset) with Blender's FBX import/export. However, bones are renamed from the format used by Aqua-Toolset for better compatibility with Blender functions such as mirroring vertex weights. Aqua-Toolset exports bones in the format `(id)name#flags`, and this add-on strips the `(id)` prefixes and moves them to `pso2_bone_id` custom properties on each bone. These IDs are added back to the bone names when exporting to `.aqp` format.

If you have a model you imported from Aqua-Toolset's FBX export, you can run the **PSO2 bone IDs to properties** operator to move the bone IDs from names to custom properties.

If you want to export to FBX, you can run the **PSO2 bone IDs to names** operator to put the bone IDs back at the start of bone names.

## Development

To build and develop the extension, first install the following requirements:

- [Blender 5.1](https://www.blender.org/download/releases/) or newer.
- [uv](https://github.com/astral-sh/uv)
- [.NET SDK 9.0](https://dotnet.microsoft.com/en-us/download/dotnet/9.0). `global.json` selects an installed 9.0 SDK to match the C++/CLI reference packs.

On Windows, also:

- [Visual Studio](https://visualstudio.microsoft.com/vs/community/) with the C# and C++ workflows installed.
- [Autodesk FBX SDK](https://aps.autodesk.com/developer/overview/fbx-sdk) version 2020.x. Existing SDK junctions are respected; otherwise the build detects an installed 2020.x SDK. Use `--fbx-sdk PATH` for a custom location.

On macOS, also the Xcode command line tools (`xcode-select --install`) for the
compiler that builds the bundled [ooz](https://github.com/powzix/ooz)
decompressor. Visual Studio and the FBX SDK are not needed there: the C++/CLI
FBX bridge is Windows-only, and `scripts/build_bin.py` builds the managed
stack with the dotnet CLI instead (a stub stands in for the bridge, see
`Directory.Build.targets`).

First, clone the repo with submodules:

```pwsh
git clone --recurse --branch release/build-20261010 https://github.com/gesori-pro/blender_pso2_tools.git
cd blender_pso2_tools
```

Then run the following commands to set up the development environment:

```pwsh
# Create a virtual environment
uv venv .venv
# You can optionally run the "activate" command this prints. Then you don't need
# to prefix some commands below with "uv run".

# Install Python modules needed for development
uv pip install .
# Set up Git hooks to format files
uv run prek install

# Download Python wheels for dependencies.
uv run scripts/wheels.py
# Build binaries needed by the add-on.
uv run scripts/build_bin.py
# Generate Python typings for the above binaries.
# On Windows, first build the optional generator:
# uv run scripts/build_bin.py --with-stubs
# (This will probably fail, but it will generate some useful typings first.)
uv run scripts/build_typings.py
```

[scripts/wheels.py](scripts/wheels.py) defines the Python dependencies used by the add-on. This script needs to be run any time the dependencies are updated, and [pso2_tools/blender_manifest.toml](pso2_tools/blender_manifest.toml) needs to be updated to list all the wheel files.

[scripts/build_bin.py](scripts/build_bin.py) needs to be run any time the PSO2-Aqua-Library submodule is updated. Run `git submodule update --init --recursive` first. Dependencies are resolved from AML's project references by MSBuild/NuGet publish, including native runtime assets. A failed build keeps the previous `bin` intact. `bin/build-info.json` records the AML commit and DLL hashes.

This build uses [PSO2-Aqua-Library at 54ea0f9](https://github.com/gesori-pro/PSO2-Aqua-Library/commit/54ea0f9346a8cd4d5baee8861d35fd6e4187d593) for Classic bone palettes, triangle strips and mesh grouping. `dotnet/AmlCompatibility.targets` applies the SoulsFormats and sparse face-group fixes to generated build copies. See [the AML update audit](docs/aml-update-20260912.md) for background.

[scripts/build_typings.py](scripts/build_typings.py) does not need to be run for the add-on to function, but it generates typings that can be helpful when editing in an IDE.

To build and install the add-on, run:

```pwsh
uv run scripts/install.py --editable
```

This will install the add-on in Blender, then symlink it back to this repo. The extension will automatically reload itself when it detects a change to its own files. (This usually crashes Blender after a while, so save your work often.)

Run the script without `--editable` to install the add-on without a symlink.

To build the add-on without installing it, e.g. for a release, run:

```pwsh
uv run scripts/build_package.py
```

## Acknowledgements

This fork exists because two people spent years on this and shared all of it.

- **[dummycount](https://github.com/dummycount)** wrote this add-on. Everything in this fork is his design, extended.
- **[Shadowth117](https://github.com/Shadowth117)** reverse engineered the formats themselves: [PSO2-Aqua-Library](https://github.com/Shadowth117/PSO2-Aqua-Library), [Aqua-Toolset](https://github.com/Shadowth117/Aqua-Toolset), and [Zamboni](https://github.com/Shadowth117/Zamboni). Every model, motion, and archive this add-on touches goes through his work.

Boundless gratitude to both.
