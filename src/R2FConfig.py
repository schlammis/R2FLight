import configparser as cp
import os

class CFG:
    k1= 'STD'
    std = { 'TZAGAIN': 4,
            'SAMPCOUNT': 300000,
            'NHARS': 9,
            'NPTS': 8,
            'MODOFF': 0,
            'FSIG': 1591.511,
            'SETTLE': 0.1,
            'SAVERAW': 0,
            'V2ANG': 90.0,
            # separate centers for the two switch states -- straight and
            # cross don't necessarily null at the same V1 (see the 11/24
            # "two V1 centers" discussion), so each is nulled independently
            'V1AMP_STRAIGHT': 5.9,
            'V1ANG_STRAIGHT': 0.0,
            'V1AMP_CROSS': 5.9,
            'V1ANG_CROSS': 0.0,
            'AUTOV1': 0,
            'AUTOTZA': 1,
            'REFPRESET': '100 pF',
            'DUTPRESET': '1 MOhm',
            'V2AMPSTART': 5.0,
            'V1AMPMAX': 6.0,
            # fraction of |V1| (the switch state's own V1 center), NOT an
            # absolute volts figure -- see R2FLight.pyw's MODDEPTH handling.
            # Keeping it relative to V1 makes the dither comparable across
            # comparisons with very different V1 magnitudes (W1/W2/W3 all
            # used the same *fraction* now, instead of landing at different
            # fractions of V1 purely because they hit the same absolute-volts
            # floor/ceiling at different V1 sizes).
            'MODDEPTH': 0.001,
            # the "Sync" button runs SYNCSCRIPTNAME out of SYNCSCRIPTDIR --
            # kept in the ini (not hardcoded) so a different machine/user
            # can point it at their own script without a code change
            'SYNCSCRIPTDIR': r'C:\myscript',
            'SYNCSCRIPTNAME': 'robo_me.vbs'}

    def __init__(self):
        self.fname = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'R2FLight.ini')
        self.cp = cp.ConfigParser()
        self.cp.read(self.fname)
        # keys actually present in the ini file at load time, before any
        # getxxxkey() call below silently auto-fills a missing one from
        # CFG.std -- lets callers distinguish "the user put this in the ini
        # themselves" from "this is just today's auto-filled default"
        # (see R2FLight.pyw's V1AMPMAX auto-default-on-preset-change logic)
        self._explicit_keys = set(self.cp[CFG.k1].keys()) if CFG.k1 in self.cp else set()

    def was_explicitly_set(self, k2):
        return self.cp.optionxform(k2) in self._explicit_keys

    def mark_explicit(self, k2):
        """Record k2 as user-set from now on (this session onward), e.g.
        after a manual config-tab edit -- see was_explicitly_set."""
        self._explicit_keys.add(self.cp.optionxform(k2))

    def save(self):
        with open( self.fname, 'w') as configfile:
            self.cp.write(configfile)

    def save_copy(self, path):
        """Write the current config to path, e.g. a per-run snapshot file."""
        with open(path, 'w') as configfile:
            self.cp.write(configfile)

    def getintkey(self,k2):
        if CFG.k1 in self.cp:
            if k2 in self.cp[CFG.k1]:
                return int(self.cp[CFG.k1][k2])
        if CFG.k1 not in self.cp:
            self.cp[CFG.k1]={}
        self.cp[CFG.k1][k2]='{0}'.format(CFG.std[k2])
        self.save()
        return int(CFG.std[k2])

    def setintkey(self,k2,val):
        if CFG.k1 not in self.cp:
            self.cp[CFG.k1]={}
        self.cp[CFG.k1][k2]='{0}'.format(val)
        self.save()
        return

    def getfloatkey(self,k2):
        if CFG.k1 in self.cp:
            if k2 in self.cp[CFG.k1]:
                return float(self.cp[CFG.k1][k2])
        if CFG.k1 not in self.cp:
            self.cp[CFG.k1]={}
        self.cp[CFG.k1][k2]='{0}'.format(CFG.std[k2])
        self.save()
        return float(CFG.std[k2])

    def setfloatkey(self,k2,val):
        if CFG.k1 not in self.cp:
            self.cp[CFG.k1]={}
        self.cp[CFG.k1][k2]='{0}'.format(val)
        self.save()
        return

    def getstrkey(self,k2):
        if CFG.k1 in self.cp:
            if k2 in self.cp[CFG.k1]:
                return self.cp[CFG.k1][k2]
        if CFG.k1 not in self.cp:
            self.cp[CFG.k1]={}
        self.cp[CFG.k1][k2]='{0}'.format(CFG.std[k2])
        self.save()
        return CFG.std[k2]

    def setstrkey(self,k2,val):
        if CFG.k1 not in self.cp:
            self.cp[CFG.k1]={}
        self.cp[CFG.k1][k2]='{0}'.format(val)
        self.save()
        return

