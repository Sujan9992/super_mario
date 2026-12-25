import numpy as np

SCREEN_W = 16
SCREEN_H = 13
_TILE_BASE = 0x500


class smb_grid:
    def __init__(self, env):
        nes = getattr(env, "unwrapped", env)
        self.ram = np.asarray(nes.ram, dtype=np.int64).copy()
        ram = self.ram

        self.screen_size_x = SCREEN_W
        self.screen_size_y = SCREEN_H

        self.mario_level_x = int(ram[0x6D]) * 256 + int(ram[0x86])
        self.mario_x = int(ram[0x3AD])  # Mario's x on the rendered screen
        self.mario_y = int(ram[0x3B8]) + 16  # top edge of (big) Mario
        self.x_start = self.mario_level_x - self.mario_x  # left edge of screen in level
        self.rendered_screen = self.get_rendered_screen()

    def get_rendered_screen(self):
        ram = self.ram

        tiles = ram[_TILE_BASE : _TILE_BASE + 2 * SCREEN_H * SCREEN_W].reshape(
            2, SCREEN_H, SCREEN_W
        )
        level = np.concatenate((tiles[0], tiles[1]), axis=1)
        start = int(np.rint(self.x_start / 16))
        cols = (start + np.arange(SCREEN_W)) % (SCREEN_W * 2)
        screen = (level[:, cols] != 0).astype(np.float32)

        x_loc = (self.mario_x + 8) // 16
        y_loc = (self.mario_y - 32) // 16
        if 0 <= x_loc < SCREEN_W and 0 <= y_loc < SCREEN_H:
            screen[y_loc, x_loc] = 2

        # Enemies
        for i in range(5):
            if ram[0x0F + i] == 1:  # enemy drawn
                ex = int(ram[0x6E + i]) * 256 + int(ram[0x87 + i]) - self.x_start
                ey = int(ram[0xCF + i])
                x_loc = (ex + 8) // 16
                y_loc = (ey + 8 - 32) // 16
                if 0 <= x_loc < SCREEN_W and 0 <= y_loc < SCREEN_H:
                    screen[y_loc, x_loc] = -1

        return screen
