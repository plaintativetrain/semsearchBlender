# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTIBILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.

from . import operators, panel, preferences, preview_cache, properties

# Order matters:
#   - preferences must register before any code that calls
#     `preferences.is_captioning_enabled()` runs (e.g. operators referencing
#     it during invoke).
#   - properties registers PropertyGroups that operators and panel refer to.
#   - preview_cache initialises the bpy.utils.previews collection.
_modules = (preferences, preview_cache, properties, operators, panel)


def register():
    for module in _modules:
        module.register()


def unregister():
    for module in reversed(_modules):
        module.unregister()
