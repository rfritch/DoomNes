-- Mesen2 testRunner Lua script: captures real emulated NES screenshots at frames 10 and 150
local count = 0
local tag = os.getenv("MESEN_SHOT_TAG") or "rom"
local outdir = os.getenv("MESEN_OUT_DIR") or "./output/"

local function save_shot(name)
  local data = emu.takeScreenshot()
  if data then
    local f = io.open(outdir .. name, "wb")
    if f then
      f:write(data)
      f:close()
    end
  end
end

emu.addEventCallback(function()
  count = count + 1
  if count == 12 then
    save_shot("mesen_" .. tag .. "_f12.png")
  elseif count == 150 then
    save_shot("mesen_" .. tag .. "_f150.png")
    emu.stop(0)
  end
end, emu.eventType.endFrame)
