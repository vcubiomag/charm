"""Write the HTML report after a charm run."""

import base64
import json
import os

from charm.report import plotting
from charm.resources import config_file, templates
from charm.settings import read_ini

_PAGE = """
<!DOCTYPE html>

<html lang="en">
<head>
  <title>CHARM report</title>
  <meta charset="utf-8">
  <style>
  div {{
    max-width:1000px;
    min-width:100px;
    align:center;
    font-family:sans-serif;
  }}
</style>
</head>

<div id="content">
    <a href="https://simnibs.github.io/simnibs/build/html/index.html">
    <img id="simnibs_logo" class="hidden" src="{simnibs_fig}" width="128" height="128" class="ribbon" alt="simnibs_logo"> </a>
</div>

<body>
<h2> Charm run summary: </h2>
<div>
{scan_text} {settings_text}
Please check the quality of the final segmentation in the viewer below. In case
of doubt, also check the quality of the inital registration between the input scan
and the atlas to see whether this step needs improvement. The SimNIBS tutorial
gives examples on how to fix the initial registration if needed.
The viewer also allows checking the registration between the T1- and T2-weighted scans.
Finally, if you use charm and/or SimNIBS in your study, please include citations
to the papers listed under the "References"-section.
</div>

<h2> Viewer for quality checking </h2>
  <div id="div_viewer">
  <canvas id="3Dviewer">
  $data_base64
  </canvas>
  </div>

  <script>
      $js_jquery
  </script>
  <script>
      $js_brainsprite
  </script>
<div class="guicontrols">
    <form>
        Background volume:<br><select id = "backimg">
            $dropdown1
        </select><br><br>
        Overlay volume:<br><select id = "overlayimg">
            $dropdown2
        </select>
    </form>
    <br>Overlay opacity<br><input type="range" min="0.0" max="1.0" value="1.0" class="opacity" id="opacity_slider" step="0.01" width="100%">
</div>
   <script>
    $( window ).on('load',function() {{
      let params = $params;
      var backList = document.getElementById("backimg");
      params.sprite = backList.options[backList.selectedIndex].text;
      var overlList = document.getElementById("overlayimg");
      params.overlay.sprite = overlList.options[overlList.selectedIndex].text;
      params.overlay.opacity = "1.0";
      var brain = brainsprite(params);
      function update() {{
        brain.sprite = document.getElementById(backList.options[backList.selectedIndex].text);
        brain.overlay.sprite = document.getElementById(overlList.options[overlList.selectedIndex].text);
        brain.init();
        brain.drawAll();
      }}
      $( backimg ).on("change",update);
      $( overlayimg ).on("change",update);
      opacity_slider.oninput = function() {{
        brain.overlay.opacity = this.value;
        brain.init();
        brain.drawAll();
      }}
    }});
</script>

<h2> References </h2>
<div>
<a href="https://www.sciencedirect.com/science/article/pii/S1053811920305309">
Puonti, O., et al., "Accurate and robust whole-head segmentation from magnetic
resonance images for individualized head modeling", NeuroImage, 219, 2020 </a>
<br>
<br> <a href="https://ieeexplore.ieee.org/document/7318340">
Thielscher, A., et al., "Field modeling for transcranial magnetic stimulation:
a useful tool to understand the physiological effects of TMS?",
IEEE EMBS 2015, Milano, Italy </a>
</div>
<p> If you used the cortical surface reconstruction pipeline from SimNIBS
(default since version 4.6), please cite
<a href="https://doi.org/10.48550/arXiv.2505.14017">
Nielsen, J. D., et al., "End-to-end Cortical Surface Reconstruction from
Clinical Magnetic Resonance Images", arXiv 2025
</a>
</p>
<p> If you used the probabilistic atlas which includes fat (default since
version 4.6), please cite
<a href="">
Diedrichsen, M., et al., "Modeling subcutaneous fat improves skull segmentation
for individualized volume conductor head models", IEEE EMBC 2025, Copenhagen,
Denmark
</a>
</p>
</body>
</html>
"""


def _settings_diff(settings, defaults):
    """The entries of settings that are missing from defaults or differ from them."""
    diff = {}
    for key, value in settings.items():
        default = defaults.get(key)
        if isinstance(value, dict) and isinstance(default, dict):
            if nested := _settings_diff(value, default):
                diff[key] = nested
        elif value != default:
            diff[key] = value
    return diff


def _get_settings_string(sub_ini, charm_ini):
    """Describe as HTML the settings in sub_ini that differ from charm_ini."""
    diff = _settings_diff(read_ini(sub_ini), read_ini(charm_ini))
    if not diff:
        return "using the standard settings listed in the charm.ini file.<br><br>"
    return (
        "using custom settings for the following fields <br><br>" + json.dumps(diff, indent=4) + " <br><br>"
    ).replace("\n", "\n<br>")


def write_report(sub_files):
    """Write the HTML report of the subject in sub_files."""
    logo = base64.b64encode(templates.report_logo.read_bytes()).decode("ascii")
    page = _PAGE.format(
        scan_text="Charm was run on a combination of T1- and T2-weighted scans"
        if os.path.exists(sub_files.T2_reg)
        else "Charm was run on a T1-weighted scan",
        simnibs_fig=f"data:image/png;base64,{logo}",
        settings_text=_get_settings_string(sub_files.settings, config_file("charm.ini")),
    )
    with open(sub_files.summary_report, "w") as f:
        f.write(plotting.viewer(sub_files, page))
