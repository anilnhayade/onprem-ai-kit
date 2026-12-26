# Render from the repo root: vhs docs/demo.tape
# Requires vhs, ttyd, and ffmpeg.

Output docs/demo.gif

Set Shell "bash"
Set FontSize 16
Set Width 1200
Set Height 720
Set Padding 22
Set Theme "Catppuccin Mocha"
Set TypingSpeed 25ms
Set Framerate 12

Hide
Type "export PATH=$HOME/.local/bin:$PATH && clear"
Enter
Sleep 500ms
Show

Type "onprem-ai-kit size --scenario examples/legal-firm-200.yaml"
Enter
Sleep 5s

Type "onprem-ai-kit compare --scenario examples/legal-firm-200.yaml --gpus h100-sxm,h200-sxm,l40s,mi300x"
Enter
Sleep 5s

Type "onprem-ai-kit models"
Enter
Sleep 3s

Type "onprem-ai-kit plan --scenario examples/agency-workstation-20.yaml --output /tmp/agency-plan.md"
Enter
Sleep 2s
