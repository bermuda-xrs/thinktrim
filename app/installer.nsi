; ThinkTrim-Setup.exe, built with NSIS (zlib/libpng licence) by app/build.py.
; Installs for the current user only (no administrator rights). The uninstaller removes only what was installed:
; never the whole folder, so a badly chosen folder cannot lose the user's own files. Prepared editions and settings
; (%LOCALAPPDATA%\ThinkTrim) are kept.
Unicode true
!include "MUI2.nsh"

Name "ThinkTrim"
OutFile "${OUTFILE}"
RequestExecutionLevel user
InstallDir "$LOCALAPPDATA\Programs\ThinkTrim"
InstallDirRegKey HKCU "Software\ThinkTrim" "InstallDir"
SetCompressor zlib
!define UNINSTALL "Software\Microsoft\Windows\CurrentVersion\Uninstall\ThinkTrim"

!insertmacro MUI_PAGE_LICENSE "${SOURCE}\LICENSE-ThinkTrim.txt"
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_RUN "$INSTDIR\ThinkTrim.exe"
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

!macro RemoveInstalled
    RMDir /r "$INSTDIR\_internal"
    RMDir /r "$INSTDIR\llama"
    RMDir /r "$INSTDIR\model"
    RMDir /r "$INSTDIR\engine-src"
    Delete "$INSTDIR\ThinkTrim.exe"
    Delete "$INSTDIR\README.txt"
    Delete "$INSTDIR\LICENSE-ThinkTrim.txt"
    Delete "$INSTDIR\LICENSE-llama.cpp.txt"
    Delete "$INSTDIR\LICENSE-Qwen3-0.6B.txt"
    Delete "$INSTDIR\packs\*.ttpack"
    RMDir "$INSTDIR\packs"
!macroend

Section "Install"
    ; only ever replace folders in a place that already holds ThinkTrim
    IfFileExists "$INSTDIR\ThinkTrim.exe" 0 fresh
        !insertmacro RemoveInstalled
        Goto copy
    fresh:
        IfFileExists "$INSTDIR\_internal\*.*" refuse
        IfFileExists "$INSTDIR\llama\*.*" refuse
        IfFileExists "$INSTDIR\model\*.*" refuse
        IfFileExists "$INSTDIR\engine-src\*.*" refuse
        Goto copy
    refuse:
        MessageBox MB_ICONSTOP "That folder already contains other files with the same names. Choose an empty folder." /SD IDOK
        Abort
    copy:
    SetOutPath "$INSTDIR"
    File /r "${SOURCE}\*.*"
    WriteUninstaller "$INSTDIR\Uninstall.exe"
    CreateShortcut "$SMPROGRAMS\ThinkTrim.lnk" "$INSTDIR\ThinkTrim.exe"
    CreateShortcut "$DESKTOP\ThinkTrim (installed).lnk" "$INSTDIR\ThinkTrim.exe"
    WriteRegStr HKCU "Software\ThinkTrim" "InstallDir" "$INSTDIR"
    WriteRegStr HKCU "${UNINSTALL}" "DisplayName" "ThinkTrim"
    WriteRegStr HKCU "${UNINSTALL}" "DisplayVersion" "${VERSION}"
    WriteRegStr HKCU "${UNINSTALL}" "DisplayIcon" "$INSTDIR\ThinkTrim.exe"
    WriteRegStr HKCU "${UNINSTALL}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
    WriteRegDWORD HKCU "${UNINSTALL}" "NoModify" 1
    WriteRegDWORD HKCU "${UNINSTALL}" "NoRepair" 1
SectionEnd

Section "Uninstall"
    !insertmacro RemoveInstalled
    Delete "$INSTDIR\Uninstall.exe"
    RMDir "$INSTDIR"
    Delete "$SMPROGRAMS\ThinkTrim.lnk"
    Delete "$DESKTOP\ThinkTrim (installed).lnk"
    DeleteRegKey HKCU "${UNINSTALL}"
    DeleteRegKey HKCU "Software\ThinkTrim"
SectionEnd
