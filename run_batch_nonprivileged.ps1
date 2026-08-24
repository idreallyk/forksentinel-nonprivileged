# Batch the fully non-privileged trajectory over many seeds, with every
# ground-truth gate demoted to a recorder.  Nothing in the loop reads the
# simulator's pose: what completes is decided by the lidar and the two depth
# heads alone, and the truth-derived verdicts are still written to the trace so
# the gates that would have fired remain measurable.
#
# The directory is taken from $PSScriptRoot rather than written out: this tree
# lives under a path with em-dashes, and Windows PowerShell reads .ps1 files as
# ANSI, which mangles them.
param(
    [int]$Start = 0,
    [int]$Count = 25,
    [string]$Tag = "batch1",
    [string]$ExtraArgs = ""
)
$d = $PSScriptRoot
$seeds = @(8104, 4271, 1517, 9033, 2648, 7791, 3364, 5920, 6183, 4406,
           1072, 8857, 2295, 7538, 3941, 6604, 5217, 9480, 1863, 4729,
           8046, 2371, 6958, 3125, 7682)
Set-Location $d
$last = [Math]::Min($Start + $Count, $seeds.Length) - 1
foreach ($i in $Start..$last) {
    $s = $seeds[$i]
    $out = Join-Path $d ("runs\{0}_seed{1}" -f $Tag, $s)
    $log = Join-Path $d ("runs\{0}_seed{1}.log" -f $Tag, $s)
    # meta.json is written once at start ("running") and again at the end, so
    # its mere presence does not mean the run finished -- resume has to look at
    # the status, or an interrupted run would be skipped forever.
    $metaPath = Join-Path $out "meta.json"
    if (Test-Path $metaPath) {
        $status = (Get-Content $metaPath -Raw | ConvertFrom-Json).status
        if ($status -ne "running") { "skip seed $s ($status)"; continue }
    }
    $extra = @()
    if ($ExtraArgs) {
        $extra = $ExtraArgs.Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries)
    }
    & C:\isaacsim\python.bat run_atomic_fulltask.py --row 3 --src-slot 4 --dst-slot 4 `
        --seed $s --out $out --no-assist --no-video --physical-cargo `
        --nonprivileged-nav --depth-dock --place-dock --no-truth-gates @extra *> $log
    "[{0}/{1}] seed {2} exit={3}" -f ($i - $Start + 1), ($last - $Start + 1), $s, $LASTEXITCODE
}
