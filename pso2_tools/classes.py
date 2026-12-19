import bpy

from .translations import CONTEXT

__classes = []


def register(cls):
    if issubclass(cls, (bpy.types.Operator, bpy.types.Panel, bpy.types.Menu,
                       bpy.types.UIList, bpy.types.Node)):
        cls.bl_translation_context = CONTEXT
        if issubclass(cls, bpy.types.Operator) and cls.__doc__ and "bl_description" not in cls.__dict__:
            cls.bl_description = " ".join(cls.__doc__.split())
    __classes.append(cls)
    return cls


def bpy_register():
    for cls in __classes:
        try:
            bpy.utils.register_class(cls)
        except ValueError:
            bpy.utils.unregister_class(cls)
            bpy.utils.register_class(cls)


def bpy_unregister():
    for cls in __classes:
        bpy.utils.unregister_class(cls)
