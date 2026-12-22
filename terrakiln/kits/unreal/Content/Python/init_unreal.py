"""Runs when the editor opens: adds a Terrakiln menu to the main menu bar."""
import unreal


def _menu():
    menus = unreal.ToolMenus.get()
    main = menus.find_menu("LevelEditor.MainMenu")
    if main is None:
        return
    sub = main.add_sub_menu(main.get_name(), "Terrakiln", "Terrakiln", "Terrakiln")
    for name, label, cmd in (
        ("TerrakilnImport", "Import place", "import terrakiln_import, importlib; importlib.reload(terrakiln_import); terrakiln_import.run()"),
        ("TerrakilnTraffic", "Rebuild traffic", "import terrakiln_import, importlib; importlib.reload(terrakiln_import); terrakiln_import.run(only_traffic=True)"),
    ):
        e = unreal.ToolMenuEntry(name=name, type=unreal.MultiBlockType.MENU_ENTRY)
        e.set_label(label)
        e.set_string_command(unreal.ToolMenuStringCommandType.PYTHON, "", cmd)
        sub.add_menu_entry("Terrakiln", e)
    menus.refresh_all_widgets()


_menu()
